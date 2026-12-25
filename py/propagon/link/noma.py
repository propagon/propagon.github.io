"""Power-domain NOMA for the downlink and grant-free NOMA for the uplink (3GPP TR 38.812).

Powered by JuliaSpace LLC.

Downlink: two users share the same resources with different powers. The far (weak) user decodes its own
signal and treats the other as noise; the near (strong) user first removes the far user's signal
(successive interference cancellation). :func:`noma_rates` and :func:`oma_rates` give the achievable rates,
:func:`superposition_ber` the exact error rates of superposed QPSK, :func:`run_downlink_noma` the coded link.

Uplink: many users send small blocks on the same resource blocks, each symbol spread over ``sf`` resource
elements with a user-specific sequence, and the receiver separates them jointly over the spreading
sequence and its antennas (MMSE) while cancelling the blocks it has decoded ("MMSE-hard IC" in clause 6.1
of TR 38.812). :func:`run_uplink_noma` simulates it with the assumptions of Table A.1-1; the enclosed
spreadsheet of the TR holds the error curves of the 3GPP companies for the same cases
(:func:`noma_cases`, :func:`company_results`).

Sources: 3GPP TR 38.812 V16.0.0; Y. Saito et al., "Non-orthogonal multiple access (NOMA) for cellular
future radio access", IEEE VTC Spring 2013.
"""
from __future__ import annotations

import functools
import json
import math
import os
from dataclasses import dataclass

import numpy as np

from .metrics import _q


@functools.lru_cache(maxsize=1)
def _data():
    with open(os.path.join(os.path.dirname(__file__), "data", "ts38812_noma.json"), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------- downlink rates
def noma_rates(snr_near_db, snr_far_db, far_power):
    """Rates ``(near, far)`` in bits per second per hertz with a fraction ``far_power`` of the power on the
    far user. The near user cancels the far user's signal, which it can always decode when its SNR is higher."""
    a = np.asarray(far_power, float)
    g1, g2 = 10 ** (np.asarray(snr_near_db, float) / 10), 10 ** (np.asarray(snr_far_db, float) / 10)
    if np.any(g1 < g2):
        raise ValueError("the near user needs the higher SNR")
    return np.log2(1 + (1 - a) * g1), np.log2(1 + a * g2 / (1 + (1 - a) * g2))


def oma_rates(snr_near_db, snr_far_db, far_share, power_share=None):
    """Rates ``(near, far)`` when the band is divided: ``far_share`` of it for the far user, with ``power_share`` of the
    power (default: the same share, a flat power spectrum)."""
    t = np.asarray(far_share, float)
    p = t if power_share is None else np.asarray(power_share, float)
    g1, g2 = 10 ** (np.asarray(snr_near_db, float) / 10), 10 ** (np.asarray(snr_far_db, float) / 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(t < 1, (1 - t) * np.log2(1 + (1 - p) * g1 / np.maximum(1 - t, 1e-12)), 0.0)
        r2 = np.where(t > 0, t * np.log2(1 + p * g2 / np.maximum(t, 1e-12)), 0.0)
    return r1, r2


def superposition_ber(snr_near_db, snr_far_db, far_power: float):
    """Exact uncoded bit error rates ``(near, far)`` of QPSK superposed on QPSK in AWGN.

    The far user slices the sum; the near user slices the far symbol, subtracts it (right or wrong) and
    slices its own. ``far_power`` must exceed one half."""
    if not 0.5 < far_power < 1:
        raise ValueError("far_power must be between 0.5 and 1")
    F, N = math.sqrt(far_power / 2), math.sqrt((1 - far_power) / 2)
    s1, s2 = (np.sqrt(10 ** (-np.asarray(v, float) / 10) / 2) for v in (snr_near_db, snr_far_db))
    far = 0.5 * (_q((F + N) / s2) + _q((F - N) / s2))
    a = _q(N / s1) - _q((F + N) / s1) + _q((2 * F + N) / s1)
    b = _q(N / s1) + _q((F - N) / s1) - _q((2 * F - N) / s1)
    return 0.5 * (a + b), far


@dataclass
class DownlinkNOMAResult:
    """Block error rates of :func:`run_downlink_noma`."""

    bler_near: float
    bler_far: float
    bler_far_at_near: float            # the near user decoding the far user's block
    rate_near: float                   # bits per symbol
    rate_far: float

    @property
    def throughput(self) -> float:
        return self.rate_near * (1 - self.bler_near) + self.rate_far * (1 - self.bler_far)


def run_downlink_noma(snr_near_db: float, snr_far_db: float, far_power: float, near=("16qam", 0.5), far=("qpsk", 0.5),
                      n_symbols: int = 1200, n_blocks: int = 50, channel: str = "awgn", max_iter: int = 20,
                      rng=None) -> DownlinkNOMAResult:
    """Two LDPC-coded blocks superposed in power: the near user decodes, re-encodes and cancels the far
    block before its own. ``near`` / ``far`` are ``(scheme, code rate)``; ``channel`` is ``"awgn"`` or ``"rayleigh"``
    (one gain per block and user, known to the receiver)."""
    from fractions import Fraction

    from .modulation import bits_per_symbol, demodulate, modulate
    from .sch import sch_decode, sch_encode, transport_block_size

    if channel not in ("awgn", "rayleigh"):
        raise ValueError("channel must be 'awgn' or 'rayleigh'")
    rng = np.random.default_rng(rng)
    streams = []
    for scheme, rate in (near, far):
        q, R = bits_per_symbol(scheme), Fraction(rate).limit_denominator(1024)
        streams.append((scheme, q, R, transport_block_size(q, R, n_re=n_symbols)))
    B, n = int(n_blocks), int(n_symbols)
    x = []
    for scheme, q, R, A in streams:
        tb = rng.integers(0, 2, (B, A), dtype=np.int8)
        x.append(np.stack([modulate(sch_encode(t, R, n * q, q), scheme) for t in tb]))
    pw = (1 - far_power, far_power)
    s = math.sqrt(pw[0]) * x[0] + math.sqrt(pw[1]) * x[1]

    def receive(snr_db):
        n0 = 10 ** (-snr_db / 10)
        h = np.ones((B, 1)) if channel == "awgn" else (
            rng.standard_normal((B, 1)) + 1j * rng.standard_normal((B, 1))) / math.sqrt(2)
        w = (rng.standard_normal((B, n)) + 1j * rng.standard_normal((B, n))) * math.sqrt(n0 / 2)
        return s + w / h, n0 / np.abs(h) ** 2

    def decode(y, i, nv):
        scheme, q, R, A = streams[i]
        nv = np.broadcast_to(nv / pw[i], y.shape)
        llr = demodulate(y / math.sqrt(pw[i]), scheme, nv, "maxlog").reshape(B, n * q)
        return sch_decode(llr, A, R, q, max_iter=max_iter).tb_ok

    yf, nf = receive(snr_far_db)
    ok_far = decode(yf, 1, nf + pw[0])
    yn, nn = receive(snr_near_db)
    ok_first = decode(yn, 1, nn + pw[0])
    clean = np.where(ok_first[:, None], yn - math.sqrt(pw[1]) * x[1], yn)
    ok_near = decode(clean, 0, nn + np.where(ok_first, 0.0, pw[1])[:, None])
    return DownlinkNOMAResult(1 - ok_near.mean(), 1 - ok_far.mean(), 1 - ok_first.mean(), streams[0][3] / n, streams[1][3] / n)


# --------------------------------------------------------------------------- spreading sequences
def spreading_sequences(kind: str = "wbe", sf: int = 4, n_users: int = 12) -> np.ndarray:
    """Unit-norm spreading sequences ``(n_users, sf)``.

    * ``"wbe"``: the Welch-bound-equality sets of TR 38.812 Tables A.4.1-1 to -4 (``sf`` 4 with 8 or 12 users,
      ``sf`` 6 with 12 or 18; the 6 x 18 set as printed misses the bound by 13 %);
    * ``"chirp"``: a closed form that meets the same bound for any ``n_users >= sf``: a perfect (Zadoff-Chu)
      sequence of length ``sf`` on ``sf`` rows of the ``n_users``-point DFT;
    * ``"musa"``: the pool of 64 QPSK-valued sequences of Table A.4.3-3 (``sf`` 4);
    * ``"none"``: no spreading (``sf`` 1), users told apart by their scrambling and channels only.
    """
    k = kind.lower()
    if k == "none":
        return np.ones((n_users, 1), complex)
    if k == "chirp":
        if n_users < sf:
            raise ValueError("a Welch-bound set needs n_users >= sf")
        i = np.arange(sf)
        c = np.exp(-1j * np.pi * i * (i + sf % 2) / sf)
        return c * np.exp(2j * np.pi * np.outer(np.arange(n_users), i) / n_users) / math.sqrt(sf)
    d = _data()["sequences"]
    if k == "wbe":
        t = d["wbe"].get(f"{sf}x{n_users}")
        if t is None:
            raise ValueError(f"TR 38.812 lists WBE sets {', '.join(sorted(d['wbe']))}; use 'chirp' for other sizes")
    elif k == "musa":
        if sf != 4 or n_users > 64:
            raise ValueError("the MUSA pool has 64 sequences of length 4")
        t = d["musa4"][:n_users]
    else:
        raise ValueError("kind must be 'wbe', 'chirp', 'musa' or 'none'")
    s = np.array([[complex(*v) for v in r] for r in t])
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def total_squared_correlation(S) -> float:
    """``sum_ij |s_i^H s_j|^2``; the Welch bound is ``n_users^2 / sf`` for ``n_users >= sf``."""
    return float(np.sum(np.abs(np.conj(S) @ np.asarray(S).T) ** 2))


# ------------------------------------------------------------------------------ uplink link level
@dataclass(frozen=True)
class NOMACase:
    """One link-level case of TR 38.812 Table 8.2-1."""

    number: int
    scenario: str
    fc: float
    n_rx: int
    model: str
    delay_spread: float
    tbs: int                     # bits
    n_users: tuple
    n_prb: int


def noma_cases() -> dict:
    """The equal-SNR, CP-OFDM cases 1 to 5 of TR 38.812 (mMTC, 700 MHz, 2 receive antennas, 6 resource blocks)."""
    return {c["number"]: NOMACase(c["number"], c["scenario"], c["fc"], c["n_rx"], c["model"], c["delay_spread"], c["tbs"],
                                  tuple(c["n_users"]), c["n_prb"]) for c in _data()["cases"]}


def company_results(case: int, n_users: int, target: float = 0.1) -> dict:
    """The companies' curves of a case with ideal channel estimation, from the spreadsheet enclosed in TR 38.812.

    ``curves`` maps a source and scheme to ``(snr_db, bler)``; ``required_snr_db`` the SNR at BLER ``target``
    (interpolated in the logarithm of the BLER), with its ``median``, ``low`` and ``high``."""
    c = next((c for c in _data()["cases"] if c["number"] == int(case)), None)
    if c is None or str(int(n_users)) not in c["curves"]:
        raise ValueError(f"no company results for case {case} with {n_users} users")
    curves = {k: (np.array(v[0]), np.array(v[1])) for k, v in c["curves"][str(int(n_users))].items()}
    req = {k: r for k, (s, b) in curves.items() if (r := required_snr(s, b, target)) is not None}
    v = np.array(list(req.values()))
    return {"curves": curves, "required_snr_db": req, "median": float(np.median(v)), "low": float(v.min()),
            "high": float(v.max())}


def required_snr(snr_db, bler, target: float = 0.1):
    """SNR where a falling BLER curve crosses ``target`` (log-linear interpolation), or None."""
    o = np.argsort(snr_db)
    s, b = np.asarray(snr_db, float)[o], np.asarray(bler, float)[o]
    for i in range(len(s) - 1):
        if b[i] >= target > b[i + 1]:
            lo = max(b[i + 1], 1e-6)
            return float(s[i] + (s[i + 1] - s[i]) * math.log(b[i] / target) / math.log(b[i] / lo))
    return None


@dataclass
class UplinkNOMAResult:
    """Block error rates of :func:`run_uplink_noma`."""

    snr_db: np.ndarray
    bler: np.ndarray                   # averaged over users
    n_users: int
    sf: int
    code_rate: float                   # TBS + CRC over coded bits
    receiver: str
    n_blocks: np.ndarray
    iterations: np.ndarray             # mean decoding rounds per slot
    spectral_efficiency: float = 0.0   # bits per resource element, all users
    snr_at_10pct: float | None = None


def run_uplink_noma(n_users: int = 12, tbs: int = 160, snr_db=(-8, -6, -4, -2), spreading="chirp", sf: int = 4,
                    scheme: str = "qpsk", receiver: str = "mmse-ic", model: str = "C", delay_spread: float = 300e-9,
                    n_rx: int = 2, n_prb: int = 6, fc: float = 700e6, speed: float = 3 / 3.6, scs_khz: float = 15,
                    n_slots: int = 50, snr_spread_db: float = 0.0, max_iter: int = 25, max_rounds: int | None = None,
                    target_errors: int | None = None, rng=None) -> UplinkNOMAResult:
    """Uplink NOMA of TR 38.812: ``n_users`` superposed in ``n_prb`` resource blocks of one slot.

    Each user sends a transport block of ``tbs`` bits (CRC, LDPC and rate matching of TS 38.212) with ``scheme`` symbols,
    each spread over ``sf`` neighbouring subcarriers (``spreading``: a kind for :func:`spreading_sequences`, or an
    ``(n_users, sf)`` array), on 12 of 14 symbols (DM-RS overhead 1/7). Users have independent TDL channels
    (``model`` of TR 38.901, ``None`` for AWGN with a random phase per antenna), known to the receiver, and a mean SNR per receive
    antenna of ``snr_db``, plus a uniform offset in ``+- snr_spread_db`` in 1 dB steps.

    ``receiver``: ``"mmse"`` (joint over the sequence and the antennas, no cancellation), ``"mmse-ic"`` (hard
    cancellation: decode every remaining user, cancel those whose CRC passes, repeat until nothing new
    decodes) or ``"single"`` (one user alone in the band: the interference-free bound).
    """
    from fractions import Fraction

    from ..cdl import TDL
    from .channel import frequency_channel
    from .modulation import bits_per_symbol, demodulate, modulate
    from .numerology import Carrier
    from .sch import sch_decode, sch_encode

    if receiver not in ("mmse", "mmse-ic", "single"):
        raise ValueError("receiver must be 'mmse', 'mmse-ic' or 'single'")
    rng = np.random.default_rng(rng)
    U = int(n_users)
    if isinstance(spreading, str):
        S = spreading_sequences(spreading, 1 if spreading == "none" else sf, max(U, sf) if spreading == "chirp" else U)[:U]
    else:
        S = np.asarray(spreading, complex)
        if S.ndim != 2 or S.shape[0] != U:
            raise ValueError("spreading must be (n_users, sf)")
    L = S.shape[1]
    car = Carrier(n_rb=n_prb, scs_khz=scs_khz)
    if car.n_sc % L:
        raise ValueError("the spreading factor must divide the number of subcarriers")
    q = bits_per_symbol(scheme)
    data = np.array([l for l in range(14) if l not in (2, 11)])
    n_blk = data.size * car.n_sc // L                                  # symbols per user
    G = n_blk * q
    R = Fraction(tbs, G).limit_denominator(1024)
    if tbs + 16 > G:
        raise ValueError("the block does not fit: lower tbs or the spreading factor")
    snr = np.atleast_1d(np.asarray(snr_db, float))
    fail, cnt, rounds, slots = (np.zeros(snr.size) for _ in range(4))
    tdl = None if model is None else TDL.from_3gpp(model, delay_spread)
    active = 1 if receiver == "single" else U
    rmax = active if max_rounds is None else int(max_rounds)
    I = np.eye(n_rx * L)
    for _ in range(int(n_slots)):
        run = np.ones(snr.size, bool) if target_errors is None else fail < target_errors
        if not run.any():
            break
        H = np.empty((U, n_rx, car.n_sc, data.size), complex)
        for u in range(U):
            if tdl is None:
                H[u] = np.exp(2j * np.pi * rng.random((n_rx, 1, 1)))
            else:
                ch = tdl.channel(fc=fc, speed=speed, times=np.array([0.0, 15e-3 / scs_khz]), n_rx=n_rx, rng=rng)
                H[u] = np.transpose(frequency_channel(ch, car)[data, :, :, 0], (2, 1, 0))
        if snr_spread_db:
            k = int(snr_spread_db)
            H = H * (10 ** (rng.integers(-k, k + 1, U) / 20))[:, None, None, None]
        # per block b: signature of user u over (antenna, chip); chips are neighbouring subcarriers
        Hb = np.moveaxis(H, 3, 1).reshape(U, data.size, n_rx, car.n_sc // L, L)
        A = np.moveaxis(Hb, 2, 3).reshape(U, n_blk, n_rx, L) * S[:, None, None, :] * math.sqrt(L)
        A = np.moveaxis(A.reshape(U, n_blk, n_rx * L), 0, 2)              # (n_blk, n_rx L, U)
        tb = rng.integers(0, 2, (U, tbs), dtype=np.int8)
        scr = rng.integers(0, 2, (U, G), dtype=np.int8)                   # user-specific scrambling
        x = np.stack([modulate(sch_encode(t, R, G, q) ^ c, scheme) for t, c in zip(tb, scr)])   # (U, n_blk)
        w = (rng.standard_normal((n_blk, n_rx * L)) + 1j * rng.standard_normal((n_blk, n_rx * L))) / math.sqrt(2)
        clean = np.einsum("brl,lb->br", A[:, :, :active], x[:active])
        for i in np.flatnonzero(run):
            n0 = 10 ** (-snr[i] / 10)
            y = clean + math.sqrt(n0) * w
            left = np.arange(active)
            for it in range(rmax):
                Al = A[:, :, left]
                C = Al @ np.conj(np.swapaxes(Al, 1, 2)) + n0 * I
                F = np.linalg.solve(C, np.concatenate([Al, y[:, :, None]], axis=2))
                mu = np.clip(np.real(np.sum(np.conj(Al) * F[:, :, :-1], axis=1)), 1e-9, 1 - 1e-9)     # (n_blk, left)
                z = np.sum(np.conj(Al) * F[:, :, -1:], axis=1) / mu
                nv = (1 - mu) / mu
                llr = demodulate(z.T.ravel(), scheme, nv.T.ravel(), "maxlog").reshape(left.size, G)
                llr = llr * (1 - 2.0 * scr[left])
                ok = sch_decode(llr, tbs, R, q, max_iter=max_iter).tb_ok
                for u in left[ok]:
                    y = y - A[:, :, u] * x[u][:, None]
                rounds[i] += 1
                left = left[~ok]
                if receiver != "mmse-ic" or not ok.any() or left.size == 0:
                    break
            fail[i] += left.size
            cnt[i] += active
            slots[i] += 1
    bl = fail / np.maximum(cnt, 1)
    return UplinkNOMAResult(snr, bl, U, L, (tbs + 16) / G, receiver, cnt.astype(int),
                            rounds / np.maximum(slots, 1), active * tbs / (n_prb * 12 * 14), required_snr(snr, bl))
