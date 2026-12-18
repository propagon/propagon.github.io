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
    layers: int = 1
    estimator: str = "perfect"
    detector: str = "mmse"
    nmse: np.ndarray | None = None      # mean NMSE of the channel estimates per SNR (estimated channels)
    n0_ratio: np.ndarray | None = None  # mean estimated / true noise variance per SNR

    def as_dict(self):
        out = {k: getattr(self, k) for k in ("tbs", "qm", "rate", "effective_rate", "G", "code_blocks",
                                             "base_graph", "seconds", "layers", "estimator", "detector")}
        for k in ("snr_db", "bler", "ber", "raw_ber", "throughput_mbps", "iterations", "blocks", "nmse", "n0_ratio"):
            v = getattr(self, k)
            out[k] = None if v is None else np.asarray(v).tolist()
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


def run_coded(carrier: Carrier, mcs_index: int = 9, table: str = "qam64", snr_db=(0, 2, 4, 6, 8, 10),
              channel=None, n_blocks: int = 10, domain: str = "freq", equalizer: str = "mmse",
              demapper: str = "maxlog", channel_factory=None, rng=None, normalize: bool = True,
              tx_weights=None, max_iter: int = 20, algorithm: str = "bp", n_prb: int | None = None,
              target_errors: int | None = None, batch: int | None = None, pdsch=None,
              cell_id: int = 0, estimator: str = "perfect", detector: str | None = None,
              k_best: int = 16, precoder=None, delay_spread: float | None = None,
              time_interpolation: str = "linear") -> CodedLinkResult:
    """Simulate an LDPC-coded link (one transport block per slot): BLER per SNR.

    The MCS sets ``Qm`` and the target rate (TS 38.214 Table 5.1.3.1-``table``) and the DL-SCH
    chain of TS 38.212 7.2 (CRC, segmentation, LDPC, rate matching rv 0) carries the block.
    Without ``pdsch`` all symbols of each slot carry data on one layer on ``n_prb`` RBs in the
    middle of the carrier, the TBS counts 156 REs per PRB and the receiver knows the channel.
    With ``pdsch`` (a :class:`~propagon.link.SharedChannel`) the slot holds that allocation:
    its DM-RS and PT-RS take their REs, the TBS uses N_DMRS^PRB, the bits are scrambled with
    the channel's RNTI and n_ID (``cell_id`` when n_ID is None), mapped onto the layers of its
    ports (one codeword, up to 4 layers, TS 38.211 7.3.1.3) and k first, then l.  Layer j goes
    to transmit antenna j (or through ``precoder``, an ``(n_tx, layers)`` matrix; total power
    1), and the DM-RS is precoded with the data, so the receiver sees the effective channel.

    Receiver: ``estimator`` ``"perfect"`` (the true effective channel and noise variance),
    ``"ls"`` or ``"lmmse"`` (estimated from the DM-RS by
    :func:`~propagon.link.estimate_channel`, noise variance too; the detector adds the
    estimate's error variance to it); ``detector`` ``"zf"``, ``"mmse"`` (default: the
    ``equalizer``), ``"kbest"`` (``k_best`` survivors) or ``"ml"`` (:func:`~propagon.link.detect`).

    ``n_blocks`` transport blocks per SNR, each over its own channel drop when
    ``channel_factory(rng)`` is given (else the same ``channel``, new noise).  Slot n draws its
    transport block, channel drop and noise from its own stream (seeded from ``rng`` and n), and
    the noise is the same draw scaled to each SNR: every SNR, estimator, detector, batch size and
    ``target_errors`` setting sees the same slots, so comparisons between runs with the same
    ``rng`` use common random numbers.  With ``target_errors`` an SNR point stops once it has
    that many block errors (``blocks`` gives the slots each SNR ran).  Slots are simulated ``batch`` at a time
    and all their code blocks decoded together (default: about two million LLRs a batch, at
    most ``target_errors`` slots).
    """
    from .detection import detect, layer_map
    from .estimation import estimate_channel
    from .sch import mcs, sch_decode, sch_encode, sch_layout, transport_block_size

    t0 = time.time()
    rng = np.random.default_rng(rng)
    base = int(rng.integers(0, 1 << 62))       # slot n uses streams [base, n] and [base, n, 1]
    qm, R = mcs(mcs_index, table)
    sch = {1: "pi/2-bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}[qm]
    sch = scheme_name(sch)
    sym = carrier.symbols_per_slot
    detector = equalizer if detector is None else detector
    if estimator not in ("perfect", "ls", "lmmse"):
        raise ValueError("estimator must be 'perfect', 'ls' or 'lmmse'")
    v = 1
    if pdsch is not None:
        from .dmrs import slot_grid
        from .sequences import descramble, scramble
        sg = slot_grid(carrier, pdsch, cell_id=cell_id)
        v = sg.n_layers
        if len(sg.codeword_layers) > 1:
            raise NotImplementedError("run_coded carries one codeword (up to 4 layers); two codewords "
                                      "arrive with Link 2.0")
        n_prb = sg.rb[1]
        G = sg.n_data_re * qm * v
        tbs = sg.tbs(qm, R)
        c_init = sg.scrambling_cinit
    else:
        if estimator != "perfect":
            raise ValueError("channel estimation needs the DM-RS: pass pdsch=SharedChannel(...)")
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
    nmse = np.zeros(snrs.size)
    n0r = np.zeros(snrs.size)
    active = np.ones(snrs.size, bool)
    lo = (carrier.n_sc - n_sc) // 2
    done = 0
    while done < nb and active.any():
        act = np.flatnonzero(active)
        m = min(batch, nb - done)
        slot_rng = [np.random.default_rng([base, done + j]) for j in range(m)]
        tb = np.stack([random_bits(tbs, r) for r in slot_rng])
        cw = sch_encode(tb, R, G, qm)
        llrs = np.empty((act.size, m, G))
        for j in range(m):
            ch = channel_factory(slot_rng[j]) if channel_factory is not None else channel
            if ch is not None and ch.coeff.shape[2] > 1 and v == 1 and precoder is None:
                ch = single_port(ch, tx_weights)
            if ch is None:
                if v > 1:
                    raise ValueError("several layers need a MIMO channel")
                H = np.ones((sym, carrier.n_sc, 1, 1), complex)
            else:
                H = _ch.frequency_channel(ch, carrier, 1)
                if normalize:
                    g = np.sqrt(np.mean(np.abs(H) ** 2) * (H.shape[3] if v == 1 and precoder is None else 1))
                    H = H / g
                    ch = ch.copy()
                    ch.coeff = ch.coeff / g
            W = _precoder(H.shape[3], v, precoder) if (v > 1 or precoder is not None) else None
            if sg is not None:
                grid = sg.map(layer_map(modulate(scramble(cw[j], c_init), sch), v))
                if W is not None:
                    grid = np.einsum("tv,vks->tks", W, grid)
            else:
                grid = np.zeros((1, carrier.n_sc, sym), complex)
                grid[0, lo:lo + n_sc] = modulate(cw[j], sch).reshape(n_sc, sym, order="F")
            Heff = H if W is None else np.einsum("skrt,tv->skrv", H, W)
            if domain == "time":
                tx = ofdm_modulate(grid, carrier)
                rx = tx if ch is None else _ch.apply_channel_time(tx, ch, carrier.sample_rate)
            else:
                rx = _ch.apply_channel_freq(grid, H)
            for a, i in enumerate(act):
                n0 = float(_ch.snr_to_n0(snrs[i]))
                ry = _ch.awgn(rx, n0=n0, rng=np.random.default_rng([base, done + j, 1]))
                y = ofdm_demodulate(ry, carrier, 1) if domain == "time" else ry
                if sg is None:
                    xh, var = equalize(y, H, n0, equalizer)
                    xh = xh[0, lo:lo + n_sc].reshape(-1, order="F")
                    var = var[0, lo:lo + n_sc].reshape(-1, order="F")
                    llr = demodulate(xh, sch, var, demapper)
                else:
                    if estimator == "perfect":
                        Hr, n0r_ = Heff, n0
                    else:
                        est = estimate_channel(y, sg, method=estimator, delay_spread=delay_spread,
                                               time=time_interpolation)
                        Hr, n0r_ = est.H, est.n0 + float(np.sum(est.err_var))
                        nmse[i] += est.nmse(Heff)
                        n0r[i] += est.n0 / n0
                    L = detect(sg.extract(y).T, sg.extract_channel(Hr), n0r_, sch, detector, k=k_best,
                               demapper=demapper)
                    llr = descramble(L.reshape(-1), c_init)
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
    est = estimator != "perfect"
    return CodedLinkResult(snr_db=snrs, bler=bler, ber=errs_b / (n_run * tbs), raw_ber=raw / (n_run * G),
                           throughput_mbps=tbs * (1 - bler) / slot_s / 1e6, iterations=its / n_run, tbs=int(tbs),
                           qm=int(qm), rate=float(R), effective_rate=tbs / G, G=int(G), code_blocks=lay.C,
                           base_graph=lay.bg, carrier=carrier, blocks=blocks, seconds=time.time() - t0,
                           layers=v, estimator=estimator, detector=detector if sg is not None else equalizer,
                           nmse=nmse / n_run if est else None, n0_ratio=n0r / n_run if est else None)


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
