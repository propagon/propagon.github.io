"""Uncoded OFDM link: bits -> TS 38.211 symbols -> resource grid -> OFDM -> Propagon channel ->
AWGN -> OFDM receiver -> equaliser -> soft demapper. Later modules add coding, reference
signals and estimated channels on top of the same chain.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import channel as _ch
from .equalizer import equalize
from .metrics import ber_awgn, ber_rayleigh, evm
from .modulation import bits_per_symbol, demodulate, modulate, random_bits, scheme_name
from .numerology import Carrier
from .ofdm import ofdm_demodulate, ofdm_modulate


@dataclass
class LinkResult:
    snr_db: np.ndarray
    ber: np.ndarray
    evm_percent: np.ndarray
    bits: np.ndarray
    scheme: str
    carrier: Carrier
    domain: str
    reference: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)
    seconds: float = 0.0

    def as_dict(self):
        return {"snr_db": self.snr_db.tolist(), "ber": self.ber.tolist(),
                "evm_percent": self.evm_percent.tolist(), "bits": self.bits.tolist(),
                "scheme": self.scheme, "domain": self.domain,
                "reference": {k: np.asarray(v).tolist() for k, v in self.reference.items()}}


def single_port(channel, tx_weights=None):
    """Copy of a channel with its transmit antennas combined by ``tx_weights`` into one port."""
    n = channel.coeff.shape[2]
    w = np.zeros(n, complex)
    if tx_weights is None:
        w[0] = 1
    else:
        w[:] = np.asarray(tx_weights, complex).ravel()
        w /= np.linalg.norm(w)
    out = channel.copy()
    out.coeff = np.einsum("trup,u->trp", channel.coeff, w)[:, :, None, :]
    return out


def run_uncoded(carrier: Carrier, scheme: str = "qpsk", snr_db=(0, 5, 10, 15, 20), channel=None,
                n_slots: int = 1, domain: str = "freq", equalizer: str = "mmse", window: int = 0,
                demapper: str = "maxlog", channel_factory=None, n_drops: int = 1, rng=None,
                normalize: bool = True, tx_weights=None, keep: int = -1) -> LinkResult:
    """Simulate an uncoded single-layer OFDM link and return BER and EVM per SNR (Es/N0).

    ``channel`` is a :class:`propagon.Channel` (one transmit antenna; several receive
    antennas are combined by the equaliser) or None for AWGN. ``channel_factory(rng)``
    draws a new channel per drop instead (``n_drops`` drops per SNR). ``domain`` is
    ``"freq"`` (one gain per resource element) or ``"time"`` (sample-level convolution with
    Doppler and delays). With ``normalize`` the channel is scaled to unit mean power per
    receive antenna, so ``snr_db`` is the average received Es/N0 (path loss removed).
    A channel with several transmit antennas is reduced to one port with ``tx_weights``
    (a precoding vector, normalised to unit norm; default: the first antenna only).
    ``result.last`` keeps the transmitted and equalised symbols of the first drop at SNR
    index ``keep``. Perfect channel knowledge: the equaliser uses the per-resource-element
    channel at the symbol centre.
    """
    t0 = time.time()
    rng = np.random.default_rng(rng)
    sch = scheme_name(scheme)
    q = bits_per_symbol(sch)
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    n_re = carrier.n_sc * carrier.symbols_per_slot * n_slots
    errs = np.zeros(snrs.size)
    nb = np.zeros(snrs.size)
    ev = np.zeros(snrs.size)
    last = {}
    for d in range(max(1, n_drops)):
        ch = channel_factory(rng) if channel_factory is not None else channel
        if ch is not None and ch.coeff.shape[2] > 1:
            ch = single_port(ch, tx_weights)
        if ch is None:
            H = np.ones((carrier.symbols_per_slot * n_slots, carrier.n_sc, 1, 1), complex)
        else:
            H = _ch.frequency_channel(ch, carrier, n_slots)
            if normalize:
                g = np.sqrt(np.mean(np.abs(H) ** 2) * H.shape[3])
                H = H / g
                ch = ch.copy()
                ch.coeff = ch.coeff / g
        # one data block per drop; the noise-free channel output is reused for every SNR
        b = random_bits(n_re * q, rng)
        x = modulate(b, sch)
        grid = x.reshape(carrier.n_sc, -1, order="F")[None]       # frequency first
        if domain == "time":
            tx = ofdm_modulate(grid, carrier, window=window)
            rx = tx if ch is None else _ch.apply_channel_time(tx, ch, carrier.sample_rate)
        else:
            rx = _ch.apply_channel_freq(grid, H)
        for i, s in enumerate(snrs):
            n0 = float(_ch.snr_to_n0(s))
            ry = _ch.awgn(rx, n0=n0, rng=rng)
            y = ofdm_demodulate(ry, carrier, n_slots) if domain == "time" else ry
            xh, var = equalize(y, H, n0, equalizer)
            xh = xh[0].reshape(-1, order="F")
            var = var[0].reshape(-1, order="F")
            llr = demodulate(xh, sch, var, demapper)
            bh = (llr < 0).astype(np.int8)
            errs[i] += np.sum(bh != b)
            nb[i] += b.size
            ev[i] += evm(x, xh) ** 2
            if d == 0 and i == keep % snrs.size:
                last = {"x": x, "x_hat": xh, "H": H}
    ref = {"awgn": ber_awgn(sch, snrs)}
    if channel is not None or channel_factory is not None:
        ref["rayleigh_flat"] = ber_rayleigh(sch, snrs)
    return LinkResult(snr_db=snrs, ber=errs / np.maximum(nb, 1), evm_percent=np.sqrt(ev / max(1, n_drops)),
                      bits=nb, scheme=sch, carrier=carrier, domain=domain, reference=ref, last=last,
                      seconds=time.time() - t0)
