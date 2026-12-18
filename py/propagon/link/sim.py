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


@dataclass
class CodedLinkResult:
    snr_db: np.ndarray
    bler: np.ndarray            # transport block error rate (TB CRC)
    ber: np.ndarray             # information bit error rate after decoding
    raw_ber: np.ndarray         # bit error rate of the hard demapper decisions (before decoding)
    throughput_mbps: np.ndarray  # TBS (1 - BLER) per slot
    iterations: np.ndarray      # mean LDPC iterations per code block
    tbs: int
    qm: int
    rate: float                 # target code rate of the MCS
    effective_rate: float       # TBS / G
    G: int
    code_blocks: int
    base_graph: int
    carrier: Carrier
    blocks: np.ndarray          # transport blocks simulated at each SNR
    seconds: float = 0.0

    def as_dict(self):
        out = {k: getattr(self, k) for k in ("tbs", "qm", "rate", "effective_rate", "G", "code_blocks",
                                             "base_graph", "seconds")}
        for k in ("snr_db", "bler", "ber", "raw_ber", "throughput_mbps", "iterations", "blocks"):
            out[k] = np.asarray(getattr(self, k)).tolist()
        return out


def run_coded(carrier: Carrier, mcs_index: int = 9, table: str = "qam64", snr_db=(0, 2, 4, 6, 8, 10),
              channel=None, n_blocks: int = 10, domain: str = "freq", equalizer: str = "mmse",
              demapper: str = "maxlog", channel_factory=None, rng=None, normalize: bool = True,
              tx_weights=None, max_iter: int = 20, algorithm: str = "bp", n_prb: int | None = None,
              target_errors: int | None = None, batch: int | None = None, pdsch=None,
              cell_id: int = 0) -> CodedLinkResult:
    """Simulate an LDPC-coded single-layer link (one transport block per slot): BLER per SNR.

    The MCS sets ``Qm`` and the target rate (TS 38.214 Table 5.1.3.1-``table``) and the DL-SCH
    chain of TS 38.212 7.2 (CRC, segmentation, LDPC, rate matching rv 0) carries the block.
    Without ``pdsch`` all symbols of each slot carry data on ``n_prb`` RBs in the middle of the
    carrier and the TBS counts 156 REs per PRB.  With ``pdsch`` (a
    :class:`~propagon.link.SharedChannel` with one port) the slot holds that allocation: its
    DM-RS and PT-RS take their REs, the TBS uses N_DMRS^PRB, the bits are scrambled with the
    channel's RNTI and n_ID (``cell_id`` when n_ID is None) and mapped k first, then l.
    Perfect channel knowledge, as in :func:`run_uncoded`.  ``n_blocks`` transport blocks per
    SNR, each over its own channel drop when ``channel_factory(rng)`` is given (else the same
    ``channel``, new noise); every SNR sees the same drops.  With ``target_errors`` an SNR point
    stops once it has that many block errors (``blocks`` gives the slots each SNR ran).  Slots
    are simulated ``batch`` at a time and all their code blocks decoded together (default:
    about two million LLRs a batch, at most ``target_errors`` slots).
    """
    from .sch import mcs, sch_decode, sch_encode, sch_layout, transport_block_size

    t0 = time.time()
    rng = np.random.default_rng(rng)
    qm, R = mcs(mcs_index, table)
    sch = {1: "pi/2-bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}[qm]
    sch = scheme_name(sch)
    sym = carrier.symbols_per_slot
    if pdsch is not None:
        from .dmrs import slot_grid
        from .sequences import descramble, scramble
        sg = slot_grid(carrier, pdsch, cell_id=cell_id)
        if sg.n_layers != 1:
            raise NotImplementedError("run_coded carries one layer (MIMO arrives with the receivers module)")
        n_prb = sg.rb[1]
        G = sg.n_data_re * qm
        tbs = sg.tbs(qm, R)
        c_init = sg.scrambling_cinit
    else:
        sg = None
        n_prb = carrier.n_rb if n_prb is None else int(n_prb)
        G = 12 * n_prb * sym * qm
        tbs = transport_block_size(qm, R, n_prb, n_symb=sym, n_dmrs_prb=0)
    n_sc = 12 * n_prb
    lay = sch_layout(tbs, R, G, qm)
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    nb = max(1, int(n_blocks))
    if batch is None:
        batch = (1 << 21) // max(1, snrs.size * G)
        if target_errors:
            batch = min(batch, int(target_errors))
    batch = max(1, min(nb, int(batch)))
    errs_tb = np.zeros(snrs.size)
    errs_b = np.zeros(snrs.size)
    raw = np.zeros(snrs.size)
    its = np.zeros(snrs.size)
    blocks = np.zeros(snrs.size, int)
    active = np.ones(snrs.size, bool)
    lo = (carrier.n_sc - n_sc) // 2
    done = 0
    while done < nb and active.any():
        act = np.flatnonzero(active)
        m = min(batch, nb - done)
        tb = random_bits(m * tbs, rng).reshape(m, tbs)
        cw = sch_encode(tb, R, G, qm)
        llrs = np.empty((act.size, m, G))
        for j in range(m):
            ch = channel_factory(rng) if channel_factory is not None else channel
            if ch is not None and ch.coeff.shape[2] > 1:
                ch = single_port(ch, tx_weights)
            if ch is None:
                H = np.ones((sym, carrier.n_sc, 1, 1), complex)
            else:
                H = _ch.frequency_channel(ch, carrier, 1)
                if normalize:
                    g = np.sqrt(np.mean(np.abs(H) ** 2) * H.shape[3])
                    H = H / g
                    ch = ch.copy()
                    ch.coeff = ch.coeff / g
            if sg is not None:
                grid = sg.map(modulate(scramble(cw[j], c_init), sch)[None])
            else:
                grid = np.zeros((1, carrier.n_sc, sym), complex)
                grid[0, lo:lo + n_sc] = modulate(cw[j], sch).reshape(n_sc, sym, order="F")
            if domain == "time":
                tx = ofdm_modulate(grid, carrier)
                rx = tx if ch is None else _ch.apply_channel_time(tx, ch, carrier.sample_rate)
            else:
                rx = _ch.apply_channel_freq(grid, H)
            for a, i in enumerate(act):
                n0 = float(_ch.snr_to_n0(snrs[i]))
                ry = _ch.awgn(rx, n0=n0, rng=rng)
                y = ofdm_demodulate(ry, carrier, 1) if domain == "time" else ry
                xh, var = equalize(y, H, n0, equalizer)
                if sg is not None:
                    llr = descramble(demodulate(sg.extract(xh[0]), sch, sg.extract(var[0]), demapper), c_init)
                else:
                    xh = xh[0, lo:lo + n_sc].reshape(-1, order="F")
                    var = var[0, lo:lo + n_sc].reshape(-1, order="F")
                    llr = demodulate(xh, sch, var, demapper)
                llrs[a, j] = llr
                raw[i] += np.sum((llr < 0) != cw[j])
        res = sch_decode(llrs, tbs, R, qm, max_iter=max_iter, algorithm=algorithm)
        errs_tb[act] += np.sum(~res.tb_ok, axis=1)
        errs_b[act] += np.sum(res.bits != tb[None], axis=(1, 2))
        its[act] += res.iterations.mean(axis=2).sum(axis=1)
        blocks[act] += m
        done += m
        if target_errors:
            active &= errs_tb < int(target_errors)
    n_run = np.maximum(blocks, 1)
    bler = errs_tb / n_run
    slot_s = 1e-3 / (carrier.scs_khz / 15)
    return CodedLinkResult(snr_db=snrs, bler=bler, ber=errs_b / (n_run * tbs), raw_ber=raw / (n_run * G),
                           throughput_mbps=tbs * (1 - bler) / slot_s / 1e6, iterations=its / n_run, tbs=int(tbs),
                           qm=int(qm), rate=float(R), effective_rate=tbs / G, G=int(G), code_blocks=lay.C,
                           base_graph=lay.bg, carrier=carrier, blocks=blocks, seconds=time.time() - t0)
