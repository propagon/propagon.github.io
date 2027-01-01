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
    drop_ber: np.ndarray | None = None      # (drops, SNRs) bit error rate of every channel drop, with a channel_factory

    def ber_interval(self, level: float = 0.95) -> tuple:
        """``(low, high)`` arrays over the SNRs: how well this run knows the bit error rate.

        With one fixed channel (or AWGN) every bit is a trial of its own. With a new channel per drop the bits of one
        drop share their fade, thus the drops are the trials (:func:`~propagon.uncertainty.rare_rate_interval`): a few
        deep fades make most of the errors, and the interval stays wide until enough of them were seen. NaN with a
        single drop."""
        from ..uncertainty import proportion_interval, rare_rate_interval
        if self.drop_ber is None:
            return proportion_interval(self.ber * self.bits, self.bits, level)
        return rare_rate_interval(self.drop_ber, 0.5, level)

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
    per_drop = np.zeros((max(1, n_drops), snrs.size))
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
            per_drop[d, i] = np.sum(bh != b)
            errs[i] += per_drop[d, i]
            nb[i] += b.size
            ev[i] += evm(x, xh) ** 2
            if d == 0 and i == keep % snrs.size:
                last = {"x": x, "x_hat": xh, "H": H}
    ref = {"awgn": ber_awgn(sch, snrs)}
    if channel is not None or channel_factory is not None:
        ref["rayleigh_flat"] = ber_rayleigh(sch, snrs)
    return LinkResult(snr_db=snrs, ber=errs / np.maximum(nb, 1), evm_percent=np.sqrt(ev / max(1, n_drops)),
                      bits=nb, scheme=sch, carrier=carrier, domain=domain, reference=ref, last=last,
                      seconds=time.time() - t0,
                      drop_ber=None if channel_factory is None else per_drop / (n_re * q))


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
    layers: int = 1
    estimator: str = "perfect"
    detector: str = "mmse"
    nmse: np.ndarray | None = None      # mean NMSE of the channel estimates per SNR (estimated channels)
    n0_ratio: np.ndarray | None = None  # mean estimated / true noise variance per SNR
    tbs_codewords: tuple = ()           # TBS of each codeword (two with 5 to 8 layers)
    bler_codewords: tuple = ()          # BLER of each codeword per SNR
    pmi_bits: float | None = None       # mean PMI payload of the CSI reports (bits)
    csi_rate: float | None = None       # mean spectral efficiency the reports promise (bit/s/Hz per PRB sample)

    def bler_interval(self, level: float = 0.95) -> tuple:
        """``(low, high)`` arrays over the SNRs: how well this run knows the block error rate, from the number of slots
        it simulated. Right also without any error: 0 errors in 100 slots means a rate of up to 3.7 %, not of 0.

        Slots are independent trials (their own noise and, with a ``channel_factory``, their own channel). The two
        transport blocks of 5 to 8 layers share a slot and count as one trial. With one fixed ``channel`` the interval
        holds for that channel only."""
        from ..uncertainty import proportion_interval
        return proportion_interval(np.asarray(self.bler) * self.blocks, self.blocks, level)

    def throughput_interval(self, level: float = 0.95) -> tuple:
        """``(low, high)`` arrays of the throughput (Mbit/s), from :meth:`bler_interval`."""
        lo, hi = self.bler_interval(level)
        full = self.tbs / (1e-3 / (self.carrier.scs_khz / 15)) / 1e6
        return full * (1 - hi), full * (1 - lo)

    def as_dict(self):
        out = {k: getattr(self, k) for k in ("tbs", "qm", "rate", "effective_rate", "G", "code_blocks",
                                             "base_graph", "seconds", "layers", "estimator", "detector",
                                             "pmi_bits", "csi_rate")}
        out["tbs_codewords"] = list(self.tbs_codewords)
        out["bler_codewords"] = [list(b) for b in self.bler_codewords]
        for k in ("snr_db", "bler", "ber", "raw_ber", "throughput_mbps", "iterations", "blocks", "nmse", "n0_ratio"):
            v = getattr(self, k)
            out[k] = None if v is None else np.asarray(v).tolist()
        out["bler_low"], out["bler_high"] = (np.asarray(v).tolist() for v in self.bler_interval())
        return out


def _precoder(n_tx: int, v: int, precoder=None) -> np.ndarray:
    """(n_tx, v) precoder of total power 1: the given matrix with unit-norm columns divided by
    sqrt(v), or by default layer j on transmit antenna j."""
    if precoder is None:
        if n_tx < v:
            raise ValueError(f"{v} layers need a channel with at least {v} transmit antennas, not {n_tx}")
        W = np.eye(n_tx, v, dtype=complex)
    else:
        W = np.asarray(precoder, complex).reshape(n_tx, v)
        W = W / np.linalg.norm(W, axis=0, keepdims=True)
    return W / np.sqrt(v)


def csi_precoder(channel, carrier: Carrier, csi, layers: int, rb: tuple, g: float = 1.0, rng=None):
    """Per-subcarrier precoder ``(n_sc, n_tx, layers)`` from the CSI report the UE sends.

    The UE measures ``channel`` at the first OFDM symbol of slot 0 (one sample per PRB, at its
    middle subcarrier, divided by ``g``), with the CSI-RS estimation noise of ``csi.snr_db``
    when ``csi.measurement_noise``, and reports the PMI of ``csi`` (a
    :class:`~propagon.link.precoding.CSIConfig`) for the PRBs ``rb = (first, count)``.
    Returns the precoder and the :class:`~propagon.link.precoding.PMIReport`.
    """
    from .precoding import csi_report
    H0 = _ch.frequency_channel(channel, carrier, 1)[0] / g                  # (n_sc, n_rx, n_tx)
    n_tx = H0.shape[2]
    perm = np.arange(n_tx) if csi.port_order is None else np.asarray(csi.port_order)
    if perm.size != n_tx:
        raise ValueError(f"port_order has {perm.size} ports, the channel {n_tx} transmit antennas")
    prbs = np.arange(rb[0], rb[0] + rb[1])
    Hs = H0[12 * prbs + 6][:, :, perm]
    n0 = float(_ch.snr_to_n0(csi.snr_db))
    if csi.measurement_noise:
        rng = np.random.default_rng(rng)
        Hs = Hs + np.sqrt(n0 / 2) * (rng.standard_normal(Hs.shape) + 1j * rng.standard_normal(Hs.shape))
    rep = csi_report(Hs, n0, layers, csi, start=carrier.n_start + rb[0])
    Wp = rep.per_prb()                                                     # (n_prb, P, v), port order
    W = np.zeros((carrier.n_sc, n_tx, layers), complex)
    W[:, :layers, :] = np.eye(layers)[None] / np.sqrt(layers)
    Wel = np.zeros_like(Wp)
    Wel[:, perm] = Wp
    W[12 * rb[0]:12 * (rb[0] + rb[1])] = np.repeat(Wel, 12, axis=0)
    return W, rep


def _check_bundling(W, carrier, rb, prg):
    """The precoder must not change inside a PRG (TS 38.214 5.1.2.3)."""
    if prg is None:
        prg = rb[1] + carrier.n_start + rb[0]
    k0 = 12 * rb[0]
    crb = carrier.n_start + rb[0] + np.arange(rb[1])
    grp = crb // prg
    Wp = W[k0:k0 + 12 * rb[1]:12]
    for gi in np.unique(grp):
        sel = Wp[grp == gi]
        if not np.allclose(sel, sel[:1], atol=1e-12):
            raise ValueError(f"the precoder changes inside a PRG of {prg} PRBs: use a finer PRG (csi.prg)")


def run_coded(carrier: Carrier, mcs_index: int = 9, table: str = "qam64", snr_db=(0, 2, 4, 6, 8, 10),
              channel=None, n_blocks: int = 10, domain: str = "freq", equalizer: str = "mmse",
              demapper: str = "maxlog", channel_factory=None, rng=None, normalize: bool = True,
              tx_weights=None, max_iter: int = 20, algorithm: str = "bp", n_prb: int | None = None,
              target_errors: int | None = None, batch: int | None = None, pdsch=None,
              cell_id: int = 0, estimator: str = "perfect", detector: str | None = None,
              k_best: int = 16, precoder=None, delay_spread: float | None = None,
              time_interpolation: str = "linear", csi=None, impairments=None,
              phase_tracking: str = "none", receiver=None) -> CodedLinkResult:
    """Simulate an LDPC-coded link (one or two transport blocks per slot): BLER per SNR.

    The MCS sets ``Qm`` and the target rate (TS 38.214 Table 5.1.3.1-``table``) and the DL-SCH
    chain of TS 38.212 7.2 (CRC, segmentation, LDPC, rate matching rv 0) carries the block.
    Without ``pdsch`` all symbols of each slot carry data on one layer on ``n_prb`` RBs in the
    middle of the carrier, the TBS counts 156 REs per PRB and the receiver knows the channel.
    With ``pdsch`` (a :class:`~propagon.link.SharedChannel`) the slot holds that allocation:
    its DM-RS and PT-RS take their REs, the TBS uses N_DMRS^PRB, the bits are scrambled with
    the channel's RNTI and n_ID (``cell_id`` when n_ID is None), mapped onto the layers of its
    ports and k first, then l.  Up to four layers carry one codeword; five to eight PDSCH
    layers carry two (TS 38.211 Table 7.3.1.3-1), each its own transport block with the same
    MCS, scrambled with its q, and both count as blocks in the BLER.  Layer j goes to
    transmit antenna j, or through ``precoder`` (an ``(n_tx, layers)`` matrix, total power
    1), or through the precoder the UE's CSI report indicates (``csi``, a
    :class:`~propagon.link.precoding.CSIConfig`: the PMI is measured ``csi.delay`` slots
    before the data, per subband, and the receiver assumes PRB bundling ``csi.prg``).  The
    DM-RS is precoded with the data, so the receiver sees the effective channel.

    Receiver: ``estimator`` ``"perfect"`` (the true effective channel and noise variance),
    ``"ls"`` or ``"lmmse"`` (estimated from the DM-RS by
    :func:`~propagon.link.estimate_channel`, noise variance too; the detector adds the
    estimate's error variance to it); ``detector`` ``"zf"``, ``"mmse"`` (default: the
    ``equalizer``), ``"kbest"`` (``k_best`` survivors) or ``"ml"`` (:func:`~propagon.link.detect`).
    ``receiver`` replaces estimation and detection with a learned receiver (a
    :class:`~propagon.link.neural.NeuralReceiver`, or any object whose ``llr(y, sg)`` returns
    the LLRs ``(n_data_re, layers, Qm)`` of a received slot); it needs ``pdsch``.

    ``n_blocks`` slots per SNR, each over its own channel drop when ``channel_factory(rng)``
    is given (else the same ``channel``, new noise).  Slot n draws its transport blocks,
    channel drop and noise from its own stream (seeded from ``rng`` and n), and the noise is
    the same draw scaled to each SNR: every SNR, estimator, detector, batch size and
    ``target_errors`` setting sees the same slots, so comparisons between runs with the same
    ``rng`` use common random numbers.  With ``csi.delay`` > 0 the channel must cover that
    many slots before the data (its clock starts at the CSI measurement; see
    :func:`~propagon.link.channel_times`).  With ``target_errors`` an SNR point stops once it
    has that many block errors (``blocks`` gives the slots each SNR ran).  Slots are simulated
    ``batch`` at a time and all their code blocks decoded together (default: about two
    million LLRs a batch, at most ``target_errors`` slots).

    Hardware impairments: ``impairments`` (a :class:`~propagon.link.impairments.Impairments`)
    runs the link in the time domain, its transmitter chain on each antenna's OFDM signal and
    its receiver chain on the noisy received signal (the same draws at every SNR).
    ``phase_tracking``: ``"none"``; ``"ptrs"`` - each symbol's common phase error from the
    PT-RS (and the DM-RS) is removed before detection (needs ``pdsch`` with a PT-RS);
    ``"cfo"`` - the slot's frequency offset, estimated from the cyclic prefix, is removed
    before the FFT; ``"cfo+ptrs"`` - both.
    """
    from .detection import detect, layer_map
    from .estimation import estimate_channel
    from .sch import mcs, sch_decode, sch_encode, sch_layout, transport_block_size

    t0 = time.time()
    rng = np.random.default_rng(rng)
    base = int(rng.integers(0, 1 << 62))       # slot n uses streams [base, n], [base, n, 1], [base, n, 2]
    qm, R = mcs(mcs_index, table)
    sch = {1: "pi/2-bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}[qm]
    sch = scheme_name(sch)
    sym = carrier.symbols_per_slot
    detector = equalizer if detector is None else detector
    if estimator not in ("perfect", "ls", "lmmse"):
        raise ValueError("estimator must be 'perfect', 'ls' or 'lmmse'")
    if receiver is not None:
        if pdsch is None:
            raise ValueError("a learned receiver needs the DM-RS: pass pdsch=SharedChannel(...)")
        estimator = detector = "neural"
    if csi is not None and precoder is not None:
        raise ValueError("give either a fixed precoder or a CSI configuration, not both")
    if phase_tracking not in ("none", "ptrs", "cfo", "cfo+ptrs"):
        raise ValueError("phase_tracking must be 'none', 'ptrs', 'cfo' or 'cfo+ptrs'")
    track_ptrs = "ptrs" in phase_tracking
    track_cfo = "cfo" in phase_tracking
    if impairments is not None or track_cfo:
        domain = "time"
    if track_ptrs or track_cfo or impairments is not None:
        from .impairments import correct_cfo, correct_phase, ptrs_phase
    v = 1
    cwl = (1,)
    if pdsch is not None:
        from .dmrs import slot_grid
        from .sequences import descramble, scramble, scrambling_cinit
        sg = slot_grid(carrier, pdsch, cell_id=cell_id)
        v = sg.n_layers
        cwl = sg.codeword_layers
        n_prb = sg.rb[1]
        Gs = [sg.n_data_re * qm * vc for vc in cwl]
        tbss = [sg.tbs(qm, R, codeword=c if len(cwl) > 1 else None) for c in range(len(cwl))]
        c_inits = [scrambling_cinit(pdsch.rnti, sg.n_id, q=c) for c in range(len(cwl))]
        if track_ptrs and not sg.ptrs_symbols:
            raise ValueError("phase_tracking='ptrs' needs a PT-RS: pdsch=SharedChannel(ptrs=PTRSConfig(...))")
    else:
        if estimator not in ("perfect", "neural"):
            raise ValueError("channel estimation needs the DM-RS: pass pdsch=SharedChannel(...)")
        if csi is not None:
            raise ValueError("CSI-based precoding needs pdsch=SharedChannel(...)")
        if track_ptrs:
            raise ValueError("phase_tracking='ptrs' needs pdsch=SharedChannel(ptrs=PTRSConfig(...))")
        sg = None
        n_prb = carrier.n_rb if n_prb is None else int(n_prb)
        Gs = [12 * n_prb * sym * qm]
        tbss = [transport_block_size(qm, R, n_prb, n_symb=sym, n_dmrs_prb=0)]
    ncw = len(cwl)
    G, tbs = sum(Gs), sum(tbss)
    lays = [sch_layout(tbss[c], R, Gs[c], qm, cwl[c]) for c in range(ncw)]
    n_sc = 12 * n_prb
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    nb = max(1, int(n_blocks))
    if batch is None:
        batch = (1 << 21) // max(1, snrs.size * G)
        if target_errors:
            batch = min(batch, int(target_errors))
    batch = max(1, min(nb, int(batch)))
    errs_tb = np.zeros((ncw, snrs.size))
    errs_b = np.zeros(snrs.size)
    raw = np.zeros(snrs.size)
    its = np.zeros(snrs.size)
    blocks = np.zeros(snrs.size, int)
    nmse = np.zeros(snrs.size)
    n0r = np.zeros(snrs.size)
    active = np.ones(snrs.size, bool)
    lo = (carrier.n_sc - n_sc) // 2
    slot_s = 1e-3 / (carrier.scs_khz / 15)
    t_data = 0.0 if csi is None else csi.delay * slot_s
    prg = None if csi is None else csi.bundling()
    pmi_bits, pmi_rate, n_pmi = 0.0, 0.0, 0
    done = 0
    while done < nb and active.any():
        act = np.flatnonzero(active)
        m = min(batch, nb - done)
        slot_rng = [np.random.default_rng([base, done + j]) for j in range(m)]
        drawn = [[random_bits(tbss[c], r) for c in range(ncw)] for r in slot_rng]   # TBs before the channel
        tb = [np.stack([d[c] for d in drawn]) for c in range(ncw)]
        cws = [sch_encode(tb[c], R, Gs[c], qm, cwl[c]) for c in range(ncw)]
        llrs = [np.empty((act.size, m, Gs[c])) for c in range(ncw)]
        for j in range(m):
            ch = channel_factory(slot_rng[j]) if channel_factory is not None else channel
            if ch is not None and ch.coeff.shape[2] > 1 and v == 1 and precoder is None and csi is None:
                ch = single_port(ch, tx_weights)
            if ch is None:
                if v > 1 or csi is not None:
                    raise ValueError("several layers and CSI need a MIMO channel")
                H = np.ones((sym, carrier.n_sc, 1, 1), complex)
            else:
                H = _ch.frequency_channel(ch, carrier, 1, start_time=t_data)
                if normalize:
                    g = np.sqrt(np.mean(np.abs(H) ** 2) * (H.shape[3] if v == 1 and precoder is None and
                                                          csi is None else 1))
                    H = H / g
                    ch = ch.copy()
                    ch.coeff = ch.coeff / g
            if csi is not None:
                W, rep = csi_precoder(ch, carrier, csi, v, sg.rb, rng=np.random.default_rng([base, done + j, 2]))
                _check_bundling(W, carrier, sg.rb, prg)
                pmi_bits += rep.bits
                pmi_rate += rep.rate / sg.rb[1]
                n_pmi += 1
                Heff = np.einsum("skrt,ktv->skrv", H, W)
            else:
                W = _precoder(H.shape[3], v, precoder) if (v > 1 or precoder is not None) else None
                Heff = H if W is None else np.einsum("skrt,tv->skrv", H, W)
            if sg is not None:
                d = [modulate(scramble(cws[c][j], c_inits[c]), sch) for c in range(ncw)]
                x = np.concatenate([layer_map(d[c], cwl[c]) for c in range(ncw)], axis=0)
                grid = sg.map(x)
                if W is not None:
                    grid = (np.einsum("ktv,vks->tks", W, grid) if W.ndim == 3 else
                            np.einsum("tv,vks->tks", W, grid))
            else:
                grid = np.zeros((1, carrier.n_sc, sym), complex)
                grid[0, lo:lo + n_sc] = modulate(cws[0][j], sch).reshape(n_sc, sym, order="F")
            if domain == "time":
                tx = ofdm_modulate(grid, carrier)
                if impairments is not None:
                    tx = impairments.transmit(tx, carrier.sample_rate, rng=np.random.default_rng([base, done + j, 3]))
                rx = tx if ch is None else _ch.apply_channel_time(tx, ch, carrier.sample_rate, start_time=t_data)
            else:
                rx = _ch.apply_channel_freq(grid, H)
            for a, i in enumerate(act):
                n0 = float(_ch.snr_to_n0(snrs[i]))
                ry = _ch.awgn(rx, n0=n0, rng=np.random.default_rng([base, done + j, 1]))
                if impairments is not None:
                    ry = impairments.receive(ry, carrier.sample_rate, rng=np.random.default_rng([base, done + j, 4]))
                if track_cfo:
                    ry = correct_cfo(ry, carrier)[0]
                y = ofdm_demodulate(ry, carrier, 1) if domain == "time" else ry
                if sg is None:
                    xh, var = equalize(y, H, n0, equalizer)
                    xh = xh[0, lo:lo + n_sc].reshape(-1, order="F")
                    var = var[0, lo:lo + n_sc].reshape(-1, order="F")
                    llr = [demodulate(xh, sch, var, demapper)]
                elif receiver is not None:
                    if track_ptrs:
                        raise ValueError("phase_tracking='ptrs' needs a channel estimate; the learned receiver has none")
                    L = np.asarray(receiver.llr(y, sg))
                    llr, l0 = [], 0
                    for c in range(ncw):
                        llr.append(descramble(L[:, l0:l0 + cwl[c]].reshape(-1), c_inits[c]))
                        l0 += cwl[c]
                else:
                    if estimator == "perfect":
                        Hr, n0r_ = Heff, n0
                    else:
                        est = estimate_channel(y, sg, method=estimator, delay_spread=delay_spread,
                                               time=time_interpolation, prg=prg if csi is not None else None)
                        Hr, n0r_ = est.H, est.n0 + float(np.sum(est.err_var))
                        nmse[i] += est.nmse(Heff)
                        n0r[i] += est.n0 / n0
                    if track_ptrs:
                        y = correct_phase(y, ptrs_phase(y, Hr, sg))
                    L = detect(sg.extract(y).T, sg.extract_channel(Hr), n0r_, sch, detector, k=k_best,
                               demapper=demapper)
                    llr, l0 = [], 0
                    for c in range(ncw):
                        llr.append(descramble(L[:, l0:l0 + cwl[c]].reshape(-1), c_inits[c]))
                        l0 += cwl[c]
                for c in range(ncw):
                    llrs[c][a, j] = llr[c]
                    raw[i] += np.sum((llr[c] < 0) != cws[c][j])
        for c in range(ncw):
            res = sch_decode(llrs[c], tbss[c], R, qm, cwl[c], max_iter=max_iter, algorithm=algorithm)
            errs_tb[c, act] += np.sum(~res.tb_ok, axis=1)
            errs_b[act] += np.sum(res.bits != tb[c][None], axis=(1, 2))
            its[act] += res.iterations.mean(axis=2).sum(axis=1) * lays[c].C / sum(x.C for x in lays)
        blocks[act] += m
        done += m
        if target_errors:
            active &= errs_tb.sum(axis=0) < int(target_errors)
    n_run = np.maximum(blocks, 1)
    bler = errs_tb.sum(axis=0) / (n_run * ncw)
    est = estimator not in ("perfect", "neural")
    thr = sum(tbss[c] * (1 - errs_tb[c] / n_run) for c in range(ncw))
    return CodedLinkResult(snr_db=snrs, bler=bler, ber=errs_b / (n_run * tbs), raw_ber=raw / (n_run * G),
                           throughput_mbps=thr / slot_s / 1e6, iterations=its / n_run, tbs=int(tbs),
                           qm=int(qm), rate=float(R), effective_rate=tbs / G, G=int(G),
                           code_blocks=sum(x.C for x in lays), base_graph=lays[0].bg, carrier=carrier,
                           blocks=blocks, seconds=time.time() - t0, layers=v, estimator=estimator,
                           detector=detector if sg is not None else equalizer,
                           nmse=nmse / n_run if est else None, n0_ratio=n0r / n_run if est else None,
                           tbs_codewords=tuple(int(t) for t in tbss),
                           bler_codewords=tuple((errs_tb[c] / n_run).tolist() for c in range(ncw)),
                           pmi_bits=pmi_bits / n_pmi if n_pmi else None,
                           csi_rate=pmi_rate / n_pmi if n_pmi else None)


@dataclass
class EstimationResult:
    snr_db: np.ndarray
    nmse: dict                  # method -> mean NMSE of the estimated effective channel per SNR
    n0_ratio: np.ndarray        # mean estimated / true noise variance per SNR
    predicted: dict             # method -> mean error variance the estimator predicts (per unit channel power)
    layers: int
    seconds: float = 0.0
    last: dict = field(default_factory=dict)

    def as_dict(self):
        return {"snr_db": self.snr_db.tolist(), "layers": self.layers, "seconds": self.seconds,
                "nmse": {k: np.asarray(v).tolist() for k, v in self.nmse.items()},
                "predicted": {k: np.asarray(v).tolist() for k, v in self.predicted.items()},
                "n0_ratio": self.n0_ratio.tolist()}


def run_estimation(carrier: Carrier, pdsch, snr_db=(0, 5, 10, 15, 20, 25, 30), channel=None,
                   channel_factory=None, n_drops: int = 10, methods=("ls", "lmmse"), domain: str = "freq",
                   rng=None, normalize: bool = True, precoder=None, delay_spread: float | None = None,
                   time_interpolation: str = "linear", cell_id: int = 0, keep: int = -1,
                   scheme: str = "16qam") -> EstimationResult:
    """Channel-estimation accuracy: NMSE of the DM-RS estimate of the effective channel per SNR.

    Each drop sends one slot of ``pdsch`` (random ``scheme`` data on all layers, layer j on
    transmit antenna j or through ``precoder``) and every method of ``methods`` (``"ls"``,
    ``"lmmse"``) estimates it at every SNR from the same received grid.  ``result.last`` keeps
    the true and estimated channels of the first drop at SNR index ``keep``.
    """
    from .dmrs import slot_grid
    from .estimation import estimate_channel

    t0 = time.time()
    rng = np.random.default_rng(rng)
    sg = slot_grid(carrier, pdsch, cell_id=cell_id)
    v = sg.n_layers
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    nm = {m: np.zeros(snrs.size) for m in methods}
    pr = {m: np.zeros(snrs.size) for m in methods}
    n0r = np.zeros(snrs.size)
    last = {}
    nd = max(1, int(n_drops))
    for d in range(nd):
        ch = channel_factory(rng) if channel_factory is not None else channel
        if ch is None:
            raise ValueError("give a channel or a channel_factory")
        H = _ch.frequency_channel(ch, carrier, 1)
        if normalize:
            g = np.sqrt(np.mean(np.abs(H) ** 2))
            H = H / g
            ch = ch.copy()
            ch.coeff = ch.coeff / g
        W = _precoder(H.shape[3], v, precoder)
        Heff = np.einsum("skrt,tv->skrv", H, W)
        x = modulate(random_bits(sg.n_data_re * v * bits_per_symbol(scheme), rng), scheme).reshape(v, -1)
        grid = np.einsum("tv,vks->tks", W, sg.map(x))
        if domain == "time":
            rx = _ch.apply_channel_time(ofdm_modulate(grid, carrier), ch, carrier.sample_rate)
        else:
            rx = _ch.apply_channel_freq(grid, H)
        p = float(np.mean(np.abs(Heff[sg.dmrs_symbols[0], 12 * sg.rb[0]:12 * (sg.rb[0] + sg.rb[1])]) ** 2))
        for i, s in enumerate(snrs):
            n0 = float(_ch.snr_to_n0(s))
            ry = _ch.awgn(rx, n0=n0, rng=rng)
            y = ofdm_demodulate(ry, carrier, 1) if domain == "time" else ry
            for k, m in enumerate(methods):
                est = estimate_channel(y, sg, method=m, delay_spread=delay_spread, time=time_interpolation)
                nm[m][i] += est.nmse(Heff) / nd
                pr[m][i] += float(np.mean(est.err_var)) / p / nd
                if k == 0:
                    n0r[i] += est.n0 / n0 / nd
                if d == 0 and i == keep % snrs.size:
                    last[m] = est
                    last["H"] = Heff
    return EstimationResult(snr_db=snrs, nmse=nm, n0_ratio=n0r, predicted=pr, layers=v,
                            seconds=time.time() - t0, last=last)
