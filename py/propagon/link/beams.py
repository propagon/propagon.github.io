"""Beam management, hybrid beamforming and near-field beam focusing.

* :func:`grid_beams` - analog beams steered to a grid of directions (uniform in the direction
  cosines of the array), optionally from a centred sub-array (wide SSB beams) and with
  quantised phase shifters; :class:`BeamCodebook`, :func:`beam_gain` (radiation pattern);
* :func:`beam_channel` - the channel seen through every pair of transmit and receive beams,
  per subcarrier, from a Propagon :class:`~propagon.Channel`;
* :func:`measure_rsrp` - L1-RSRP as TS 38.215 5.1.1/5.1.2 defines it (linear average of the
  power per resource element of the SSS or CSI-RS), measured from noisy least-squares
  estimates averaged per resource block;
* :func:`rsrp_code`, :func:`diff_rsrp_code`, :func:`l1_rsrp_report` - the 7-bit and 4-bit
  report mappings of TS 38.133 Tables 10.1.6.1-1 and -2 and the CRI/SSBRI + RSRP report of
  TS 38.214 5.2.1.4.3 (up to four beams; field widths of TS 38.212 Table 6.3.1.1.2-6);
* :func:`beam_management` - the three procedures of TR 38.802 V14.2.0 6.1.6.1 on one channel: P1 SSB
  sweep (wide beams, the UE may sweep its beams over bursts), P2 CSI-RS refinement (narrow
  beams around the best SSB beam, repetition off), P3 UE beam refinement (one CSI-RS beam
  repeated, repetition on), against an exhaustive search and the digital optimum;
* :func:`hybrid_precoding`, :func:`spectral_efficiency`, :func:`svd_beamforming` - fully
  connected hybrid precoding and combining by orthogonal matching pursuit over a beam
  dictionary (El Ayach et al., arXiv:1305.2460, with one analog matrix for all subcarriers),
  the sub-connected architecture by alternating minimisation with phase extraction, analog
  beams picked from a beam sweep with a digital precoder on top, and quantised phase shifters;
* :func:`spherical_response`, :func:`focus_beam`, :func:`polar_codebook` - near-field beam
  focusing with exact element distances, and the polar-domain codebook of Cui and Dai
  (arXiv:2108.07581) that samples angle uniformly in sine and distance as
  r = Z (1 - sin^2 theta) / s.

Weights follow one convention at both ends: a beam toward direction d has weights
``conj(a(d)) / sqrt(N)`` with ``a(d) = exp(j k d . p)``, the array response that the Propagon
channel models use, and is applied without conjugation (``w_rx^T H w_tx``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tables import beam_tables

C0 = 299792458.0


# --- arrays and beams -------------------------------------------------------------------------
def _unit(zen_deg, az_deg):
    t, p = np.deg2rad(zen_deg), np.deg2rad(az_deg)
    return np.stack(np.broadcast_arrays(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1)


def array_response(array, fc: float, zenith_deg, azimuth_deg) -> np.ndarray:
    """a(d) = exp(j k d . p) of the array's elements (local coordinates), shape ``(..., S)``."""
    pos = array.with_fc(fc).element_positions()
    d = _unit(np.asarray(zenith_deg, float), np.asarray(azimuth_deg, float))
    return np.exp(2j * np.pi * fc / C0 * d @ pos.T)


@dataclass
class BeamCodebook:
    """Unit-norm beam weights ``(S, B)`` and the local direction of each beam (degrees)."""

    weights: np.ndarray
    zenith: np.ndarray
    azimuth: np.ndarray
    name: str = ""

    @property
    def n_beams(self) -> int:
        return self.weights.shape[1]

    @property
    def u(self) -> np.ndarray:
        """Horizontal direction cosine sin(zenith) sin(azimuth)."""
        return np.sin(np.deg2rad(self.zenith)) * np.sin(np.deg2rad(self.azimuth))

    @property
    def v(self) -> np.ndarray:
        """Vertical direction cosine cos(zenith)."""
        return np.cos(np.deg2rad(self.zenith))

    def subset(self, idx, name: str | None = None) -> BeamCodebook:
        idx = np.asarray(idx)
        return BeamCodebook(self.weights[:, idx], self.zenith[idx], self.azimuth[idx], name or self.name)


def quantize_phase(w, bits: int | None):
    """Weights with each phase rounded to a ``bits``-bit phase shifter (moduli kept)."""
    if bits is None:
        return np.asarray(w)
    step = 2 * np.pi / 2 ** int(bits)
    w = np.asarray(w)
    return np.abs(w) * np.exp(1j * step * np.round(np.angle(w) / step))


def _active_mask(array, active, pol):
    pos = array.element_positions()
    mask = np.ones(len(pos), bool)
    if active is not None:
        ra, ca = active
        ys, zs = np.unique(np.round(pos[:, 1], 12)), np.unique(np.round(pos[:, 2], 12))
        if ra > zs.size or ca > ys.size:
            raise ValueError(f"sub-array {active} is larger than the array ({zs.size} x {ys.size})")
        z0, y0 = (zs.size - ra) // 2, (ys.size - ca) // 2
        mask &= np.isin(np.round(pos[:, 2], 12), zs[z0:z0 + ra]) & np.isin(np.round(pos[:, 1], 12), ys[y0:y0 + ca])
    if pol is not None:
        mask &= np.arange(len(pos)) % array.n_pol == int(pol)
    return mask


def grid_beams(array, fc: float, n_az: int = 8, n_el: int = 1, az_range=(-60.0, 60.0), zen_range=(90.0, 90.0),
               active=None, phase_bits: int | None = None, pol: int | None = None, name: str = "") -> BeamCodebook:
    """Beams to ``n_el x n_az`` directions: azimuth uniform in sin(azimuth) over ``az_range``,
    zenith uniform in cos(zenith) over ``zen_range`` (bin centres), in the array's local
    coordinates (broadside = azimuth 0, zenith 90).

    ``active = (rows, cols)`` uses only the centred sub-array (wider beams, as for SSBs),
    ``pol`` only one polarisation of a dual-polarised array (default: both, same weight),
    ``phase_bits`` quantises the phase shifters. Beam order: azimuth fastest.
    """
    arr = array.with_fc(fc)
    s0, s1 = np.sin(np.deg2rad(az_range[0])), np.sin(np.deg2rad(az_range[1]))
    u = s0 + (np.arange(n_az) + 0.5) * (s1 - s0) / n_az
    c0, c1 = np.cos(np.deg2rad(zen_range[1])), np.cos(np.deg2rad(zen_range[0]))
    v = c0 + (np.arange(n_el) + 0.5) * (c1 - c0) / n_el if n_el > 1 else np.array([np.cos(np.deg2rad(np.mean(zen_range)))])
    az = np.rad2deg(np.arcsin(np.clip(u, -1, 1)))
    zen = np.rad2deg(np.arccos(np.clip(v, -1, 1)))
    Z, A = np.meshgrid(zen[::-1] if n_el > 1 else zen, az, indexing="ij")
    Z, A = Z.ravel(), A.ravel()
    mask = _active_mask(arr, active, pol)
    W = np.conj(array_response(arr, fc, Z, A)).T * mask[:, None]
    W = quantize_phase(W, phase_bits)
    W = W / np.linalg.norm(W, axis=0, keepdims=True)
    return BeamCodebook(W, Z, A, name)


def beam_gain(array, fc: float, weights, zenith_deg, azimuth_deg) -> np.ndarray:
    """Radiation pattern (linear, dBi when converted) of beams ``weights (S,)`` or ``(S, B)``
    toward local directions; includes the element pattern and both polarisations."""
    arr = array.with_fc(fc)
    w = np.asarray(weights)
    w = w[:, None] if w.ndim == 1 else w
    zen, az = np.broadcast_arrays(np.asarray(zenith_deg, float), np.asarray(azimuth_deg, float))
    ft, fp = arr.field_local(np.deg2rad(zen), np.deg2rad(az))
    a = array_response(arr, fc, zen, az)
    return np.abs((ft * a) @ w) ** 2 + np.abs((fp * a) @ w) ** 2


# --- channels through beams ---------------------------------------------------------------------
def _cb(w):
    return w.weights if isinstance(w, BeamCodebook) else np.asarray(w)


def channel_freq(channel, freqs, snapshot: int | None = None) -> np.ndarray:
    """H(f) per snapshot ``(T, K, U, S)`` of a Propagon channel at baseband ``freqs`` (Hz)."""
    c = np.asarray(channel.coeff)
    tau = np.asarray(channel.delays, float)
    tau = tau - tau.min()
    if snapshot is not None:
        c, tau = c[snapshot:snapshot + 1], tau[snapshot:snapshot + 1]
    E = np.exp(-2j * np.pi * np.asarray(freqs)[None, :, None] * tau[:, None, :])
    return np.einsum("tusp,tkp->tkus", c, E, optimize=True)


def beam_channel(channel, tx, rx=None, freqs=(0.0,), snapshot: int | None = None) -> np.ndarray:
    """Effective channel ``w_rx^T H(f) w_tx`` for every receive beam q and transmit beam b,
    shape ``(T, K, Q, B)``; ``rx=None`` uses each receive port alone (Q = U)."""
    c = np.asarray(channel.coeff)
    tau = np.asarray(channel.delays, float)
    tau = tau - tau.min()
    if snapshot is not None:
        c, tau = c[snapshot:snapshot + 1], tau[snapshot:snapshot + 1]
    Wt = _cb(tx)
    Wr = np.eye(c.shape[1]) if rx is None else _cb(rx)
    g = np.einsum("tusp,sb->tubp", c, Wt, optimize=True)
    g = np.einsum("uq,tubp->tqbp", Wr, g, optimize=True)
    E = np.exp(-2j * np.pi * np.asarray(freqs, float)[None, :, None] * tau[:, None, :])
    return np.einsum("tqbp,tkp->tkqb", g, E, optimize=True)


# --- L1-RSRP measurement and report --------------------------------------------------------------
def measure_rsrp(h, snr_db: float, rng=None, group: int = 12) -> np.ndarray:
    """L1-RSRP estimates (linear, in units of the noise power per resource element) from the
    effective channel ``h (..., K)`` at the K reference-signal REs.

    Each RE gives a least-squares estimate sqrt(snr) h + n with unit-variance noise; estimates
    are averaged coherently over ``group`` REs (one resource block: 12 for the SSS, 3 for a
    density-3 CSI-RS), their power is averaged over the groups and the noise bias 1/group is
    removed (TS 38.215: linear average of the power per RE). The coherent average cuts the
    noise but reads low where the channel changes within a group; ``group=1`` is unbiased for
    any channel. Floored at 1e-3.
    """
    rng = np.random.default_rng(rng)
    h = np.asarray(h)
    K = h.shape[-1]
    y = np.sqrt(10 ** (snr_db / 10)) * h
    y = y + np.sqrt(0.5) * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape))
    parts = np.split(np.arange(K), np.arange(int(group), K, int(group)))     # consecutive REs
    p = np.stack([np.abs(y[..., ix].mean(axis=-1)) ** 2 - 1.0 / ix.size for ix in parts], axis=-1)
    return np.maximum(p.mean(axis=-1), 1e-3)


def noise_dbm_per_re(scs_khz: float, noise_figure_db: float = 7.0) -> float:
    """Thermal noise per resource element: -174 dBm/Hz + NF + 10 log10(SCS)."""
    return -174.0 + float(noise_figure_db) + 10 * np.log10(float(scs_khz) * 1e3)


def rsrp_code(rsrp_dbm):
    """7-bit L1-RSRP report value (TS 38.133 Table 10.1.6.1-1): RSRP_16 below -140 dBm,
    RSRP_k for -157 + k <= RSRP < -156 + k, RSRP_113 at -44 dBm and above."""
    t = beam_tables()["l1_rsrp"]["absolute"]
    lo, first, last = t["low_dbm"], t["first_code"], t["last_code"]
    k = np.floor(np.asarray(rsrp_dbm, float)) - lo + first + 1
    return np.clip(k, first, last).astype(int)


def rsrp_value(code):
    """The RSRP (dBm) a report value stands for: the middle of its 1 dB interval (the ends
    for RSRP_16 and RSRP_113: -140.5 and -43.5 dBm)."""
    t = beam_tables()["l1_rsrp"]["absolute"]
    return t["low_dbm"] + (np.asarray(code, float) - t["first_code"] - 1) + 0.5


def diff_rsrp_code(delta_db):
    """4-bit differential L1-RSRP (TS 38.133 Table 10.1.6.1-2): DIFFRSRP_k for
    -2k >= delta > -2(k + 1), DIFFRSRP_15 at -30 dB and below."""
    t = beam_tables()["l1_rsrp"]["differential"]
    d = -np.asarray(delta_db, float) / t["step_db"]
    return np.clip(np.floor(d), 0, t["codes"] - 1).astype(int)


def diff_rsrp_value(code):
    """The difference (dB) a differential report value stands for (middle of its 2 dB step)."""
    t = beam_tables()["l1_rsrp"]["differential"]
    return -t["step_db"] * (np.asarray(code, float) + 0.5)


@dataclass
class L1RSRPReport:
    """A CRI/SSBRI + L1-RSRP report (TS 38.214 5.2.1.4.3): the reported resource indices
    (strongest first), the 7-bit code of the strongest, 4-bit differential codes of the others,
    the RSRP values the gNB reads from them, and the payload in bits."""

    indices: np.ndarray
    rsrp_code: int
    diff_codes: np.ndarray
    rsrp_dbm: np.ndarray
    bits: int


def l1_rsrp_report(rsrp_dbm, n_report: int = 4) -> L1RSRPReport:
    """Report the ``n_report`` (1 to 4) strongest of the measured ``rsrp_dbm`` (one per resource)."""
    r = np.asarray(rsrp_dbm, float).ravel()
    n = int(n_report)
    if not 1 <= n <= 4:
        raise ValueError("nrofReportedRS is 1 to 4")
    n = min(n, r.size)
    idx = np.argsort(-r, kind="stable")[:n]
    c0 = int(rsrp_code(r[idx[0]]))
    dc = diff_rsrp_code(r[idx[1:]] - r[idx[0]])
    t = beam_tables()["l1_rsrp"]
    vals = np.concatenate([[rsrp_value(c0)], rsrp_value(c0) + diff_rsrp_value(dc)])
    width = int(np.ceil(np.log2(r.size))) if r.size > 1 else 0
    bits = n * width + t["absolute"]["bits"] + (n - 1) * t["differential"]["bits"]
    return L1RSRPReport(idx, c0, dc, vals, bits)


# --- beam management (P1, P2, P3) ---------------------------------------------------------------
@dataclass
class BeamManagementResult:
    """Outcome of :func:`beam_management`.

    Gains are wideband beamforming gains in dB relative to the mean gain of one antenna pair
    (so 10 log10(S U) is the most a beam pair can get on a single plane wave): after P1, after
    P2 and after P3, the best pair of the exhaustive search over the narrow codebooks, and the
    digital optimum (dominant eigenvector at the transmitter, maximum-ratio combining per
    subcarrier). ``rsrp_*`` are measured L1-RSRP in dBm (rows: UE beams); ``resources`` counts
    reference-signal transmissions per stage; ``report`` is the P2 CRI report.
    """

    gain_db: dict
    choice: dict
    rsrp_ssb: np.ndarray = field(repr=False)
    rsrp_csirs: np.ndarray = field(repr=False)
    rsrp_p3: np.ndarray = field(repr=False)
    csirs_beams: np.ndarray = field(repr=False)
    resources: dict = field(default_factory=dict)
    report: L1RSRPReport | None = None

    def as_dict(self) -> dict:
        out = {"gain_db": self.gain_db, "choice": self.choice, "resources": self.resources,
               "rsrp_ssb": self.rsrp_ssb.tolist(), "rsrp_csirs": self.rsrp_csirs.tolist(),
               "rsrp_p3": self.rsrp_p3.tolist(), "csirs_beams": self.csirs_beams.tolist()}
        if self.report is not None:
            out["report"] = {"indices": self.report.indices.tolist(), "rsrp_code": self.report.rsrp_code,
                             "diff_codes": self.report.diff_codes.tolist(),
                             "rsrp_dbm": self.report.rsrp_dbm.tolist(), "bits": self.report.bits}
        return out


def nearest_beams(codebook: BeamCodebook, u: float, v: float, n: int) -> np.ndarray:
    """Indices of the ``n`` beams of ``codebook`` closest to direction cosines (u, v)."""
    d = (codebook.u - u) ** 2 + (codebook.v - v) ** 2
    return np.argsort(d, kind="stable")[:int(n)]


def beam_management(channel, ssb: BeamCodebook, narrow: BeamCodebook, ue: BeamCodebook, snr_db: float = 0.0,
                    refine: int = 8, ue_sweep_p1: bool = True, scs_khz: float = 120.0, n_rb_csirs: int = 32,
                    noise_figure_db: float = 10.0, n_report: int = 4, snapshot: int = 0, rng=None) -> BeamManagementResult:
    """P1, P2 and P3 on one channel snapshot.

    ``snr_db`` is the SNR per resource element between one transmit and one receive antenna
    (before any beamforming). P1: the SSS of each SSB beam is measured with every UE beam
    (``ue_sweep_p1``: one UE beam per SSB burst) or with the first UE port alone. P2: the
    ``refine`` beams of ``narrow`` nearest the best SSB beam are sent on a 1-port density-3
    CSI-RS over ``n_rb_csirs`` resource blocks and measured with the P1 UE beam. P3: the best
    CSI-RS beam is repeated once per UE beam. The SSB is 240 subcarriers at ``scs_khz``.
    """
    rng = np.random.default_rng(rng)
    scs = float(scs_khz) * 1e3
    f_sss = (np.arange(127) - 63) * scs
    f_csi = (np.arange(3 * int(n_rb_csirs)) * 4 - 6 * int(n_rb_csirs)) * scs
    f_all = (np.arange(0, 12 * int(n_rb_csirs), 2) - 6 * int(n_rb_csirs)) * scs
    H = channel_freq(channel, f_all, snapshot)[0]                              # (K, U, S)
    norm = float(np.mean(np.abs(H) ** 2))
    H = H / np.sqrt(norm)
    noise_dbm = noise_dbm_per_re(scs_khz, noise_figure_db)

    class _Ch:                                                                 # normalised channel
        coeff = np.asarray(channel.coeff)[snapshot:snapshot + 1] / np.sqrt(norm)
        delays = np.asarray(channel.delays)[snapshot:snapshot + 1]

    def rsrp(h, group):
        return 10 * np.log10(measure_rsrp(h, snr_db, rng, group)) + noise_dbm

    def gain(tx_w, rx_w):
        return float(np.mean(np.abs(np.einsum("u,kus,s->k", rx_w, H, tx_w)) ** 2))

    # P1: SSB sweep
    rx1 = ue if ue_sweep_p1 else BeamCodebook(np.eye(ue.weights.shape[0])[:, :1], ue.zenith[:1], ue.azimuth[:1])
    h1 = beam_channel(_Ch, ssb, rx1, f_sss)[0]                                 # (127, Q, B)
    r1 = rsrp(np.moveaxis(h1, 0, -1), 12)                                      # (Q, B)
    q1, b1 = np.unravel_index(int(np.argmax(r1)), r1.shape)
    # P2: CSI-RS refinement around the SSB beam, measured with the P1 UE beam
    cand = nearest_beams(narrow, float(ssb.u[b1]), float(ssb.v[b1]), refine)
    h2 = beam_channel(_Ch, narrow.subset(cand), rx1.subset([q1]), f_csi)[0][:, 0, :]  # (K, refine)
    r2 = rsrp(h2.T, 3)
    rep = l1_rsrp_report(r2, n_report)
    b2 = int(cand[rep.indices[0]])
    # P3: UE refinement on the repeated CSI-RS beam
    h3 = beam_channel(_Ch, narrow.subset([b2]), ue, f_csi)[0][:, :, 0]          # (K, Q)
    r3 = rsrp(h3.T, 3)
    q3 = int(np.argmax(r3))
    rx_p1 = rx1.weights[:, q1]
    g = {"p1": gain(ssb.weights[:, b1], rx_p1), "p2": gain(narrow.weights[:, b2], rx_p1),
         "p3": gain(narrow.weights[:, b2], ue.weights[:, q3])}
    full = np.mean(np.abs(ue.weights.T[None] @ (H @ narrow.weights)) ** 2, axis=0)  # (Q, B)
    qe, be = np.unravel_index(int(np.argmax(full)), full.shape)
    g["exhaustive"] = float(full[qe, be])
    R = np.einsum("kus,kut->st", np.conj(H), H) / H.shape[0]
    g["optimum"] = float(np.linalg.eigvalsh(R)[-1])
    gain_db = {k: float(10 * np.log10(max(v, 1e-12))) for k, v in g.items()}
    choice = {"ssb": int(b1), "ue_p1": int(q1), "csirs": b2, "ue_p3": q3, "exhaustive": (int(be), int(qe)),
              "candidates": cand.tolist()}
    Q = rx1.n_beams
    resources = {"p1": ssb.n_beams * Q, "p2": len(cand), "p3": ue.n_beams,
                 "exhaustive": narrow.n_beams * ue.n_beams, "p1_bursts": Q}
    return BeamManagementResult(gain_db, choice, r1, r2, r3, cand, resources, rep)


# --- hybrid beamforming -------------------------------------------------------------------------
def svd_beamforming(H, n_streams: int):
    """Fully digital precoder and combiner per subcarrier: right and left singular vectors,
    ``F (K, S, Ns)`` with ||F_k||_F^2 = Ns and ``W (K, U, Ns)``; ``H`` is (K, U, S)."""
    U, _, Vh = np.linalg.svd(np.asarray(H))
    ns = int(n_streams)
    return np.conj(np.swapaxes(Vh, -1, -2))[..., :ns], np.conj(U[..., :ns])


def _whitener(R, tol: float = 1e-9):
    """M with M R M^H = I on the range of the Hermitian ``R (..., n, n)`` (zero rows elsewhere)."""
    ev, V = np.linalg.eigh(R)
    big = ev > tol * np.max(ev, axis=-1, keepdims=True)
    sc = np.where(big, 1 / np.sqrt(np.where(big, ev, 1.0)), 0.0)
    return np.conj(np.swapaxes(V * sc[..., None, :], -1, -2))


def spectral_efficiency(H, F, W, snr_db) -> np.ndarray:
    """Mean over subcarriers of log2 det(I + snr/Ns Rn^-1 W^T H F F^H H^H W*), Rn = W^T W*,
    for each SNR (equal power per stream, noise of unit variance per receive antenna).

    ``F (K, S, Ns)`` with ||F_k||_F^2 = Ns, ``W (K, U, Ns)`` applied as ``W^T y``.
    """
    H, F, W = np.asarray(H), np.asarray(F), np.asarray(W)
    ns = F.shape[-1]
    G = np.swapaxes(W, -1, -2) @ H @ F                                        # (K, Ns, Ns)
    Ge = _whitener(np.swapaxes(W, -1, -2) @ np.conj(W)) @ G
    ev = np.clip(np.linalg.eigvalsh(Ge @ np.conj(np.swapaxes(Ge, -1, -2))), 0, None)
    snr = 10 ** (np.atleast_1d(np.asarray(snr_db, float)) / 10)
    return np.array([np.mean(np.sum(np.log2(1 + s / ns * ev), axis=-1)) for s in snr])


def _omp(F_opt, A, n_rf):
    """Simultaneous OMP: pick ``n_rf`` columns of the dictionary ``A (S, G)`` that best span
    ``F_opt (K, S, Ns)`` on all subcarriers; return (indices, F_rf (S, n_rf), F_bb (K, n_rf, Ns))."""
    K, S, ns = F_opt.shape
    Fo = np.moveaxis(F_opt, 0, 1).reshape(S, K * ns)                          # (S, K Ns)
    res = Fo.copy()
    idx = []
    for _ in range(int(n_rf)):
        psi = np.conj(A.T) @ res
        score = np.sum(np.abs(psi) ** 2, axis=1)
        score[idx] = -1
        idx.append(int(np.argmax(score)))
        Frf = A[:, idx]
        Fbb = np.linalg.pinv(Frf) @ Fo
        res = Fo - Frf @ Fbb
        nr = np.linalg.norm(res)
        if nr < 1e-12:
            break
        res = res / nr
    Frf = A[:, idx]
    Fbb = np.linalg.pinv(Frf) @ Fo
    return np.array(idx), Frf, np.moveaxis(Fbb.reshape(len(idx), K, ns), 1, 0)


def _subarray(F_opt, n_rf, iters=20):
    """Sub-connected hybrid precoder: each RF chain drives S / n_rf consecutive elements with
    phase-only weights; alternating minimisation of ||F_opt - F_rf F_bb|| with phase extraction."""
    S = F_opt.shape[1]
    if S % n_rf:
        raise ValueError("the number of elements must be a multiple of the number of RF chains")
    m = S // n_rf
    blk = np.repeat(np.arange(n_rf), m)
    mask = blk[:, None] == np.arange(n_rf)[None, :]
    start = np.repeat(F_opt.mean(axis=0)[:, :1], n_rf, axis=1)
    Frf = np.where(mask, np.exp(1j * np.angle(start + 1e-30)), 0) / np.sqrt(m)
    for _ in range(int(iters)):
        Fbb = np.linalg.pinv(Frf)[None] @ F_opt                                # (K, n_rf, ns)
        X = np.sum(F_opt @ np.conj(np.swapaxes(Fbb, -1, -2)), axis=0)           # (S, n_rf)
        Frf = np.where(mask, np.exp(1j * np.angle(X + 1e-30)), 0) / np.sqrt(m)
    Fbb = np.linalg.pinv(Frf)[None] @ F_opt
    return Frf, Fbb


def digital_part(H, F_rf, W_rf, n_streams: int):
    """Best digital precoder and combiner per subcarrier on top of analog ``F_rf (S, Nt)`` and
    ``W_rf (U, Nr)``: SVD of the effective channel whitened for the analog combiner's noise
    (W_rf^T W_rf*) and the precoder's power (F_rf^H F_rf). Returns ``F (K, S, Ns)`` with
    ||F_k||_F^2 <= Ns (= Ns unless the analog beams span fewer than Ns dimensions) and
    ``W (K, U, Ns)``."""
    ns = int(n_streams)
    He = W_rf.T[None] @ np.asarray(H) @ F_rf[None]                              # (K, Nr, Nt)
    Mr = _whitener(W_rf.T @ np.conj(W_rf))
    Mt = _whitener(np.conj(F_rf.T) @ F_rf)
    U, _, Vh = np.linalg.svd(Mr[None] @ He @ np.conj(Mt.T)[None])
    F = F_rf[None] @ (np.conj(Mt.T)[None] @ np.conj(np.swapaxes(Vh, -1, -2))[..., :ns])
    W = W_rf[None] @ (Mr.T[None] @ np.conj(U[..., :ns]))
    return F, W


@dataclass
class HybridResult:
    """Hybrid precoder ``F (K, S, Ns)`` and combiner ``W (K, U, Ns)``, their analog parts
    ``F_rf (S, N_RF)``, ``W_rf (U, N_RF)``, and the dictionary indices chosen (if any)."""

    F: np.ndarray = field(repr=False)
    W: np.ndarray = field(repr=False)
    F_rf: np.ndarray = field(repr=False)
    W_rf: np.ndarray = field(repr=False)
    tx_beams: np.ndarray | None = None
    rx_beams: np.ndarray | None = None


def hybrid_precoding(H, n_streams: int, n_rf: int, tx: BeamCodebook | None = None, rx: BeamCodebook | None = None,
                     method: str = "omp", n_rf_rx: int | None = None, phase_bits: int | None = None,
                     overlap: float = 0.5) -> HybridResult:
    """Hybrid precoding and combining for the channel ``H (K, U, S)`` with one analog matrix for
    all subcarriers and a digital matrix per subcarrier.

    * ``"omp"`` - fully connected; the analog beams are the dictionary columns (``tx``/``rx``
      beam codebooks) that orthogonal matching pursuit picks to approximate the SVD precoder
      (and combiner) on all subcarriers (El Ayach et al.);
    * ``"beams"`` - fully connected; the analog beams are the ``n_rf`` strongest transmit /
      receive beam pairs of an exhaustive sweep whose beams overlap no chosen beam by more than
      ``overlap`` (|w_i^H w_j|), then SVD on the effective ``N_RF x N_RF`` channel per
      subcarrier: the NR way (beam management, then digital CSI);
    * ``"subarray"`` - sub-connected: RF chain i drives elements i S/N_RF .. (i + 1) S/N_RF - 1
      with phase-only weights (alternating minimisation); the receiver is fully digital.

    ``phase_bits`` quantises the analog phase shifters before the digital part is computed.
    """
    H = np.asarray(H)
    U = H.shape[1]
    ns, nrt = int(n_streams), int(n_rf)
    nrr = nrt if n_rf_rx is None else int(n_rf_rx)
    if ns > min(nrt, nrr):
        raise ValueError("need at least as many RF chains as streams")
    F_opt, W_opt = svd_beamforming(H, ns)
    tb = rb = None
    if method == "omp":
        if tx is None or rx is None:
            raise ValueError("OMP needs transmit and receive dictionaries (beam codebooks)")
        tb, Frf, _ = _omp(F_opt, tx.weights, nrt)
        rb, Wrf, _ = _omp(np.conj(W_opt), rx.weights.conj(), nrr)
        Wrf = np.conj(Wrf)
    elif method == "beams":
        if tx is None or rx is None:
            raise ValueError("beam selection needs transmit and receive codebooks")
        G = np.mean(np.abs(rx.weights.T[None] @ (H @ tx.weights)) ** 2, axis=0)
        ct = np.abs(np.conj(tx.weights.T) @ tx.weights)                       # beam overlaps
        cr = np.abs(np.conj(rx.weights.T) @ rx.weights)
        tb, rb = [], []
        for _ in range(min(nrt, nrr)):
            Gm = G.copy()
            if tb:                      # skip beams whose main lobe overlaps a chosen one
                Gm[np.any(cr[:, rb] > overlap, axis=1), :] = -1
                Gm[:, np.any(ct[:, tb] > overlap, axis=1)] = -1
            if Gm.max() < 0:
                break
            q, b = np.unravel_index(int(np.argmax(Gm)), Gm.shape)
            rb.append(int(q))
            tb.append(int(b))
        tb, rb = np.array(tb), np.array(rb)
        Frf, Wrf = tx.weights[:, tb], rx.weights[:, rb]
    elif method == "subarray":
        Frf, _ = _subarray(F_opt, nrt)
        Wrf = np.eye(U)
    else:
        raise ValueError("method is 'omp', 'beams' or 'subarray'")
    if phase_bits is not None:
        Frf = quantize_phase(Frf, phase_bits)
        if method != "subarray":
            Wrf = quantize_phase(Wrf, phase_bits)
    F, W = digital_part(H, Frf, Wrf, ns)
    return HybridResult(F, W, Frf, Wrf, None if tb is None else np.asarray(tb), None if rb is None else np.asarray(rb))


# --- near field -------------------------------------------------------------------------------
def spherical_response(positions, fc: float, points) -> np.ndarray:
    """exp(-j k (|x - p| - |x|)) for element positions ``p (S, 3)`` and points ``x (..., 3)``
    (metres, array centre at the origin): the exact array response, phase relative to the
    centre. Far away it tends to exp(j k d . p), the plane-wave response."""
    p = np.asarray(positions, float)
    x = np.asarray(points, float)
    r = np.linalg.norm(x[..., None, :] - p, axis=-1)
    return np.exp(-2j * np.pi * fc / C0 * (r - np.linalg.norm(x, axis=-1)[..., None]))


def focus_beam(positions, fc: float, point) -> np.ndarray:
    """Unit-norm weights that focus on ``point``: conj of the spherical response."""
    a = spherical_response(positions, fc, point)
    return np.conj(a) / np.sqrt(a.shape[-1])


def ula_positions(n: int, fc: float, spacing: float = 0.5) -> np.ndarray:
    """A uniform linear array along y, centred at the origin, broadside +x (metres)."""
    lam = C0 / fc
    return np.stack([np.zeros(n), (np.arange(n) - (n - 1) / 2) * spacing * lam, np.zeros(n)], axis=1)


def polar_codebook(n: int, fc: float, spacing: float = 0.5, beta: float = 1.6, rho_min: float = 1.0,
                   rho_max: float | None = None, oversample: int = 1):
    """Polar-domain codebook of a ULA (Cui and Dai, Algorithm 1): sines theta_n = (2n - N + 1) / N
    and distances r_{s,n} = Z (1 - theta_n^2) / s for s = 1, 2, ... while Z / s >= ``rho_min``,
    plus the far-field beams (s = 0), with Z = N^2 d^2 / (2 beta^2 lambda). Returns
    ``(sin_theta, r)`` arrays (r = inf for the far-field beams); ``beta = 1.6`` keeps the
    column coherence of neighbouring distance rings near 0.5. ``oversample`` > 1 samples the
    sines O times more densely (the paper's grid, O = 1, loses up to 3.9 dB between beams,
    like a DFT codebook)."""
    lam = C0 / fc
    d = spacing * lam
    Z = n ** 2 * d ** 2 / (2 * beta ** 2 * lam)
    m = int(n) * int(oversample)
    th = (2 * np.arange(m) - m + 1) / m
    st, rr = list(th), [np.inf] * m
    s = 1
    while Z / s >= rho_min:
        r = Z * (1 - th ** 2) / s
        keep = r >= rho_min if rho_max is None else (r >= rho_min) & (r <= rho_max)
        st += list(th[keep])
        rr += list(r[keep])
        s += 1
    return np.array(st), np.array(rr)


def polar_points(sin_theta, r):
    """Cartesian points (x broadside, y along the ULA) of polar coordinates; r = inf gives a
    far point (1e9 m) in that direction."""
    st = np.asarray(sin_theta, float)
    rr = np.where(np.isinf(r), 1e9, np.asarray(r, float))
    ct = np.sqrt(np.clip(1 - st ** 2, 0, None))
    return np.stack([rr * ct, rr * st, np.zeros_like(rr)], axis=-1)
