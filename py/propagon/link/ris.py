"""RIS-assisted links (Link 3.0 module 4): the wideband cascaded channel, configuration,
training and estimation of the cascaded channel, and the surface reconfigured in the loop.

A reconfigurable intelligent surface adds one path per unit cell to a link, so the channel is
linear in the cells' reflection coefficients ``v`` (``|v_m| = 1``, or 0 for a cell that is
switched off):

    H(f) = h_d(f) + sum_m c_m(f) v_m,    c_m(f) = g_m e^{-j 2 pi f tau_m},

where ``g_m`` is cell m's cascaded gain at the carrier with reflection 1 (the path-loss model of
Tang et al., IEEE TWC 2021, with exact spherical distances: :meth:`propagon.ris.RIS.cascade`),
``tau_m`` its path delay and f the baseband frequency of a subcarrier.  Everything here works on
that structure:

* :func:`ris_channel` builds it for a transmitter, a surface and a receiver (or a receiver track)
  on a carrier, with a free-space direct path that may be attenuated or blocked, or any Propagon
  channel as the direct part; :class:`RISChannel` gives the response of any configuration, its
  gain, and a :class:`propagon.Channel` for :func:`~propagon.link.run_coded`.
* :func:`configure` maximises the received power over the band (element by element, exact for
  continuous phases and for b-bit phases), :func:`quantisation_loss_db` is the large-surface loss
  of b-bit phases, ``(2^b / pi sin(pi / 2^b))^2`` (Wu & Zhang, IEEE TCOM 2020, Prop. 1: 3.9, 0.9,
  0.2 dB for 1, 2, 3 bits).
* :func:`training_patterns` and :func:`estimate_cascaded`: the receiver measures one pilot OFDM
  symbol per surface configuration and solves for the direct channel and every cell's (or cell
  group's) cascaded channel by least squares.  DFT (or, for 1-bit surfaces, Hadamard) patterns
  reach the variance ``n0 / T`` for every unknown with T symbols, against ``n0`` and ``2 n0`` for
  switching the cells on one at a time (Jensen & De Carvalho, ICASSP 2020); grouping cells cuts
  the training (Zheng & Zhang, IEEE WCL 2020).
* :func:`steering_codebook` and :func:`sweep`: beam training without any channel estimate, one
  pilot symbol per codeword of far-field beams.
* :func:`run_loop`: a receiver moving along a track while the surface is reconfigured every few
  slots from fresh training (or a sweep), with the training overhead and the ageing of the
  configuration between updates.

Not modelled: mutual coupling and angle-dependent reflection of the cells, the surface's
frequency response (each cell reflects the whole band with the same coefficient), and the
control delay of the surface.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0


# ---------------------------------------------------------------------------------------------
# the cascaded channel
# ---------------------------------------------------------------------------------------------
@dataclass
class RISChannel:
    """Wideband channel of a link with one surface: ``H(f) = h_d(f) + sum_m c_m(f) v_m``.

    ``freqs`` (K,) are the baseband frequencies of the subcarriers (Hz), ``direct`` (T, K, R)
    the direct part's response (zero when blocked), ``gains`` (T, R, M) the cascaded gain of
    every cell at the carrier with reflection 1, ``delays`` (T, M) the cells' path delays and
    ``direct_delay`` (T,) the direct path's, both after the earliest arrival (the receiver's
    timing).  All responses are divided by ``scale`` (by default the RMS response of the best
    configuration at the first time, so an SNR is the SNR of that link).
    """

    freqs: np.ndarray
    direct: np.ndarray
    gains: np.ndarray
    delays: np.ndarray
    direct_delay: np.ndarray
    times: np.ndarray
    fc: float
    scale: float = 1.0
    ris: object = None
    tx_position: np.ndarray | None = None
    rx_positions: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return self.gains.shape[-1]

    @property
    def n_rx(self) -> int:
        return self.gains.shape[1]

    @property
    def n_times(self) -> int:
        return self.gains.shape[0]

    def cascaded(self, t: int = 0, freqs=None) -> np.ndarray:
        """Per-cell responses ``(K, R, M)`` at time index ``t`` (reflection 1, scaled)."""
        f = self.freqs if freqs is None else np.asarray(freqs, float)
        E = np.exp(-2j * np.pi * f[:, None] * self.delays[t][None, :])            # (K, M)
        return E[:, None, :] * (self.gains[t] / self.scale)[None]

    def direct_response(self, t: int = 0, freqs=None) -> np.ndarray:
        """Direct part ``(K, R)`` at time index ``t`` (scaled)."""
        if freqs is None:
            return self.direct[t] / self.scale
        f = np.asarray(freqs, float)
        idx = np.searchsorted(self.freqs, f).clip(0, self.freqs.size - 1)
        return self.direct[t][idx] / self.scale

    def response(self, v, t: int = 0, freqs=None) -> np.ndarray:
        """Response ``(K, R)`` of configuration ``v`` (M reflection coefficients)."""
        v = np.asarray(v, complex)
        return self.direct_response(t, freqs) + self.cascaded(t, freqs) @ v

    def gain_db(self, v, t: int = 0) -> float:
        """Mean power of the response (over subcarriers and antennas, after ``scale``), in dB."""
        return float(10 * np.log10(np.mean(np.abs(self.response(v, t)) ** 2) + 1e-300))

    def channel(self, v, t: int | None = None):
        """A :class:`propagon.Channel` (one transmit antenna) of configuration ``v``: the direct
        path (a single LOS tap; a Propagon direct channel keeps its own taps) and one tap per
        cell, at time index ``t`` (None: every time).  Use it with ``run_coded(...,
        normalize=False)``."""
        from ..simulation import Channel

        ts = range(self.n_times) if t is None else [int(t)]
        v = np.asarray(v, complex)
        coeffs, delays = [], []
        for i in ts:
            c = (self.gains[i] * v[None]) / self.scale                              # (R, M)
            dd = self.info.get("direct_taps")
            if dd is None:
                d0 = self.direct[i][self.freqs.size // 2] * np.exp(
                    2j * np.pi * self.freqs[self.freqs.size // 2] * self.direct_delay[i]) / self.scale
                c = np.concatenate([d0[:, None], c], axis=1)
                tau = np.concatenate([[self.direct_delay[i]], self.delays[i]])
            else:
                c = np.concatenate([dd["coeff"][i] / self.scale, c], axis=1)
                tau = np.concatenate([dd["delays"][i], self.delays[i]])
            coeffs.append(c[:, None, :])
            delays.append(tau)
        T = len(coeffs)
        rx = np.zeros((T, 3)) if self.rx_positions is None else self.rx_positions[list(ts), 0]
        return Channel(coeff=np.stack(coeffs), delays=np.stack(delays), fc=self.fc,
                       times=np.asarray(self.times, float)[list(ts)], rx_positions=rx,
                       tx_position=np.zeros(3) if self.tx_position is None else self.tx_position,
                       state="RIS", los=True, loss_db=np.zeros(T), lsp={}, name="RIS link")


def _rx_array(rx_positions, n_rx: int, spacing: float, axis=(0.0, 1.0, 0.0)):
    """(T, R, 3) antenna positions: ``n_rx`` along ``axis`` around each reference position."""
    p = np.atleast_2d(np.asarray(rx_positions, float))
    off = (np.arange(n_rx) - (n_rx - 1) / 2) * spacing
    return p[:, None, :] + off[None, :, None] * np.asarray(axis, float)[None, None, :]


def ris_channel(ris, tx_position, rx_positions, carrier, times=None, direct="los",
                direct_loss_db: float = 0.0, n_rx: int = 1, rx_spacing: float | None = None,
                scale="ideal") -> RISChannel:
    """The channel of a link through ``ris`` (a :class:`propagon.ris.RIS`) on ``carrier``.

    ``rx_positions`` (3,) or (T, 3) is the receiver (a track: one row per time in ``times``),
    with ``n_rx`` antennas ``rx_spacing`` apart (default half a wavelength) along y; the
    transmitter at ``tx_position`` has one isotropic antenna, the cells follow the surface's
    model (pattern, gain, amplitude).  ``direct`` ``"los"`` adds the free-space path, weakened
    by ``direct_loss_db`` (a blockage; ``inf`` removes it), ``None`` leaves it out, and a
    :class:`propagon.Channel` (one transmit antenna, ``n_rx`` receive antennas, one snapshot per
    time) is used as the direct part as it is: any Propagon channel, so the surface can be added
    to a 3GPP or ray-traced link.  ``scale`` ``"ideal"`` divides every response by the RMS
    response of the best continuous configuration at the first time (so an SNR is that link's),
    or a number (1: absolute channel gains).
    """
    fc = float(ris.fc)
    lam = SPEED_OF_LIGHT / fc
    spacing = lam / 2 if rx_spacing is None else float(rx_spacing)
    rxa = _rx_array(rx_positions, int(n_rx), spacing)                       # (T, R, 3)
    T, R = rxa.shape[:2]
    t = np.zeros(T) if times is None else np.asarray(times, float)
    if t.size != T:
        raise ValueError("times must have one entry per receiver position")
    f = np.asarray(carrier.subcarrier_frequencies(), float)
    tx = np.asarray(tx_position, float)
    surf = copy.copy(ris)
    surf.phase = np.zeros(ris.n_cells)
    g, L = surf.cascade(np.repeat(tx[None], T * R, 0), rxa.reshape(-1, 3), fc)
    gains = g.reshape(T, R, -1)
    tau_cells = L.reshape(T, R, -1)[:, 0] / SPEED_OF_LIGHT                  # (T, M) from antenna 0
    info = {}
    if direct is None or (isinstance(direct, str) and direct == "none") or np.isinf(direct_loss_db):
        d_direct = np.linalg.norm(rxa - tx, axis=-1)
        tau_d = d_direct[:, 0] / SPEED_OF_LIGHT
        hd = np.zeros((T, f.size, R), complex)
        has_direct = False
    elif isinstance(direct, str) and direct == "los":
        d_direct = np.linalg.norm(rxa - tx, axis=-1)                        # (T, R)
        tau_d = d_direct[:, 0] / SPEED_OF_LIGHT
        a = lam / (4 * np.pi * d_direct) * 10 ** (-float(direct_loss_db) / 20)
        g_d = a * np.exp(-2j * np.pi * d_direct / lam)                      # (T, R) at the carrier
        has_direct = True
    else:                                                                   # a Propagon channel
        ch = direct
        c = np.asarray(ch.coeff)[:, :, 0, :]                                # (T, R, P)
        dl = np.asarray(ch.delays, float)
        dl = dl.reshape(dl.shape[0], -1)[:, :c.shape[-1]] if dl.ndim > 2 else dl
        if c.shape[0] != T or c.shape[1] != R:
            raise ValueError(f"the direct channel has {c.shape[0]} snapshots and {c.shape[1]} receive "
                             f"antennas, the link {T} and {R}")
        tau_d = dl.min(axis=1)
        has_direct = True
    ref = np.minimum(tau_d, tau_cells.min(axis=1)) if has_direct else tau_cells.min(axis=1)
    delays = tau_cells - ref[:, None]
    if isinstance(direct, str) and direct == "los" and has_direct:
        # the per-antenna carrier phase is in g_d; the wideband phase uses antenna 0's delay
        hd = g_d[:, None, :] * np.exp(-2j * np.pi * f[None, :, None] * (tau_d - ref)[:, None, None])
        direct_delay = tau_d - ref
    elif has_direct:
        tau_rel = dl - ref[:, None]
        hd = np.einsum("tkp,trp->tkr", np.exp(-2j * np.pi * f[None, :, None] * tau_rel[:, None, :]), c)
        info["direct_taps"] = {"coeff": c, "delays": tau_rel}
        direct_delay = tau_d - ref
    else:
        direct_delay = tau_d - ref
    rc = RISChannel(freqs=f, direct=hd, gains=gains, delays=delays, direct_delay=direct_delay, times=t,
                    fc=fc, scale=1.0, ris=ris, tx_position=tx, rx_positions=rxa, info=info)
    if isinstance(scale, str):
        if scale != "ideal":
            raise ValueError("scale must be 'ideal' or a number")
        v = configure(rc, 0)
        rc.scale = float(np.sqrt(np.mean(np.abs(rc.response(v, 0)) ** 2)))
    else:
        rc.scale = float(scale)
    return rc


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def quantisation_loss_db(bits) -> float:
    """Loss of b-bit phases against continuous ones on a large surface, ``-10 lg eta(b)`` with
    ``eta(b) = ((2^b / pi) sin(pi / 2^b))^2`` (Wu & Zhang, IEEE TCOM 68(3), 2020, Prop. 1)."""
    n = 2.0 ** np.asarray(bits, float)
    return -20 * np.log10(n / np.pi * np.sin(np.pi / n))


def quantise(v, bits: int | None):
    """Reflection coefficients rounded to the nearest of ``2^bits`` phases (0, 2 pi / 2^b, ...);
    zeros (cells switched off) stay zero."""
    v = np.asarray(v, complex)
    if bits is None:
        return v
    step = 2 * np.pi / 2 ** int(bits)
    on = np.abs(v) > 0
    out = np.zeros_like(v)
    out[on] = np.exp(1j * np.round(np.angle(v[on]) / step) * step)
    return out


def _levels(bits):
    return None if bits is None else np.exp(2j * np.pi * np.arange(2 ** int(bits)) / 2 ** int(bits))


def configure(rc: RISChannel, t: int = 0, bits: int | None = None, n_freqs: int | None = 32,
              sweeps: int = 2, cascaded=None, direct=None, start=None, parallel: int = 4) -> np.ndarray:
    """Reflection coefficients that maximise the received power summed over the band and the
    receive antennas.

    Starts from co-phasing every cell with the direct path at the centre subcarrier of the
    first antenna (with no direct path, with each other).  Then ``parallel`` rounds move all
    cells at once to their best phase given the others (kept only while the power grows), and
    ``sweeps`` rounds update one cell at a time, ``v_m = e^{j arg sum_k c_m(f_k)^H a_k}`` with
    ``a_k`` the response without cell m: the exact optimum per cell, for continuous phases and
    (nearest level) for ``bits``-bit phases, so the power never decreases.  ``n_freqs``
    subcarriers spread over the band take part (None: all).  ``cascaded`` (K, R, M) and
    ``direct`` (K, R) replace the true channel, e.g. by an estimate (:func:`estimate_cascaded`)
    on the same subcarriers.
    """
    if cascaded is None:
        K = rc.freqs.size
        sel = np.arange(K) if n_freqs is None or n_freqs >= K else np.linspace(0, K - 1, int(n_freqs)).round().astype(int)
        C = rc.cascaded(t, rc.freqs[sel])
        h = rc.direct_response(t)[sel]
    else:
        C, h = np.asarray(cascaded), np.asarray(direct)
        K = C.shape[0]
        sel = np.arange(K) if n_freqs is None or n_freqs >= K else np.linspace(0, K - 1, int(n_freqs)).round().astype(int)
        C, h = C[sel], h[sel]
    k0 = C.shape[0] // 2
    lv = _levels(bits)
    if start is None:
        ref = h[k0, 0] if np.abs(h[k0, 0]) > 0 else 1.0
        v = np.exp(1j * (np.angle(ref) - np.angle(C[k0, 0])))
        v = quantise(v, bits)
    else:
        v = np.asarray(start, complex).copy()
    H = h + C @ v                                                              # (K', R)
    p = float(np.sum(np.abs(H) ** 2))
    for _ in range(int(parallel)):
        z = np.einsum("krm,kr->m", np.conj(C), H) - np.sum(np.abs(C) ** 2, axis=(0, 1)) * v
        if lv is None:
            vn = np.where(np.abs(z) > 0, np.exp(1j * np.angle(z)), v)
        else:
            vn = lv[np.argmax(np.real(np.conj(lv)[:, None] * z[None]), axis=0)]
        Hn = h + C @ vn
        pn = float(np.sum(np.abs(Hn) ** 2))
        if pn <= p * (1 + 1e-12):
            break
        v, H, p = vn, Hn, pn
    for _ in range(int(sweeps)):
        changed = 0
        for m in range(v.size):
            cm = C[:, :, m]
            a = H - cm * v[m]
            z = np.sum(np.conj(cm) * a)
            if lv is None:
                new = np.exp(1j * np.angle(z)) if abs(z) > 0 else v[m]
            else:
                new = lv[int(np.argmax(np.real(np.conj(lv) * z)))]
            if new != v[m]:
                H = a + cm * new
                v[m] = new
                changed += 1
        if changed == 0:
            break
    return v


# ---------------------------------------------------------------------------------------------
# training and estimation of the cascaded channel
# ---------------------------------------------------------------------------------------------
def _hadamard(n: int) -> np.ndarray:
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def training_patterns(n_unknowns: int, kind: str = "dft", n_symbols: int | None = None) -> np.ndarray:
    """``(T, n_unknowns)`` surface settings for training: row t is the reflection of each cell
    (or group) during pilot symbol t; together with the always-present direct path the
    unknowns are ``n_unknowns + 1``.

    ``"dft"``: columns 1 to n of a T-point DFT (T >= n + 1; needs T phase levels), ``"hadamard"``:
    columns 1 to n of a Sylvester Hadamard matrix (T a power of two >= n + 1; a 1-bit surface can
    do it), both with orthogonal columns, so least squares gives every unknown the variance
    ``n0 / T`` (Jensen & De Carvalho, ICASSP 2020); ``"onoff"``: all cells off for the first
    symbol, then one cell on at a time (T = n + 1; variance n0 for the direct path, 2 n0 for each
    cell).
    """
    n = int(n_unknowns)
    if kind == "dft":
        T = n + 1 if n_symbols is None else int(n_symbols)
        if T < n + 1:
            raise ValueError(f"DFT training needs at least {n + 1} symbols")
        F = np.exp(-2j * np.pi * np.outer(np.arange(T), np.arange(n + 1)) / T)
        return F[:, 1:]
    if kind == "hadamard":
        T = int(2 ** np.ceil(np.log2(max(n + 1, n_symbols or 0))))
        return _hadamard(T)[:, 1:n + 1].astype(complex)
    if kind == "onoff":
        return np.vstack([np.zeros((1, n)), np.eye(n)]).astype(complex)
    raise ValueError("kind must be 'dft', 'hadamard' or 'onoff'")


def cell_groups(ris, group=(1, 1)) -> np.ndarray:
    """Group index of every cell (row-major) for blocks of ``group = (rows, cols)`` adjacent cells."""
    gr, gc = int(group[0]), int(group[1])
    r = np.arange(ris.rows)[:, None] // gr
    c = np.arange(ris.cols)[None, :] // gc
    ncol = -(-ris.cols // gc)
    return (r * ncol + c).ravel()


@dataclass
class CascadedEstimate:
    """Least-squares estimate of the direct channel ``direct (K, R)`` and the group channels
    ``cascaded (K, R, G)`` (the sum of the cells of each group), with the training used."""

    direct: np.ndarray
    cascaded: np.ndarray
    groups: np.ndarray
    patterns: np.ndarray
    n0: float
    nmse_db: float
    kind: str

    @property
    def n_symbols(self) -> int:
        return self.patterns.shape[0]

    def configure(self, bits: int | None = None, n_freqs: int | None = 32, sweeps: int = 3) -> np.ndarray:
        """Best configuration for the estimate, expanded from groups to cells."""
        vg = configure(None, cascaded=self.cascaded, direct=self.direct, bits=bits, n_freqs=n_freqs,
                       sweeps=sweeps)
        return vg[self.groups]


def _denoise(X, freqs, max_delay):
    """Keep the delay taps of X (K, ...) within [0, max_delay] (plus one tap of margin) on the
    subcarrier grid: a projection onto band-limited responses."""
    K = X.shape[0]
    df = float(np.median(np.diff(freqs))) if K > 1 else 1.0
    n_tap = int(np.ceil(max_delay * df * K)) + 2
    if n_tap >= K:
        return X
    k = np.arange(K)
    taps = np.r_[np.arange(-1, n_tap)]
    B = np.exp(-2j * np.pi * np.outer(k, taps) / K)                           # (K, n_tap + 1)
    Q, _ = np.linalg.qr(B)
    sh = X.shape
    Y = X.reshape(K, -1)
    return (Q @ (Q.conj().T @ Y)).reshape(sh)


def _least_squares(Psi, Y, kind):
    """Least squares ``Psi x = Y``: for DFT and Hadamard training ``Psi^H Psi = T I``, so it is
    ``Psi^H Y / T``; for on/off training the direct path is the first symbol and each cell the
    difference to it; otherwise the general solution."""
    T = Psi.shape[0]
    if kind == "dft":                                   # Psi^H Y / T as an inverse FFT
        return np.fft.ifft(Y, axis=0)[:Psi.shape[1]]
    if kind == "hadamard":
        return Psi.conj().T @ Y / T
    if kind == "onoff":
        return np.vstack([Y[:1], Y[1:] - Y[:1]])
    return np.linalg.lstsq(Psi, Y, rcond=None)[0]


def estimate_cascaded(rc: RISChannel, snr_db: float, t: int = 0, kind: str = "dft", group=(1, 1),
                      n_symbols: int | None = None, rng=None, denoise: bool = True,
                      max_delay: float | None = None) -> CascadedEstimate:
    """Estimate the direct channel and the cascaded channel of every cell group from training.

    The transmitter sends ``T`` pilot OFDM symbols (value 1 on every subcarrier) while the
    surface steps through :func:`training_patterns` ``kind`` over the groups of
    :func:`cell_groups` ``group`` (cells of a group share their reflection); the receiver sees
    ``y_t(f) = h_d(f) + sum_g c_g(f) phi_{t, g} + n`` at ``snr_db`` (per subcarrier, against the
    channel's ``scale``) and solves least squares per subcarrier.  ``denoise`` then keeps the
    delays within ``max_delay`` (default the cyclic prefix of 15 kHz scaled to the subcarrier
    spacing, i.e. 7 % of the symbol) over the band.  ``nmse_db`` is the error of all estimated
    unknowns (direct and group channels) against the true ones, relative to their mean power.
    """
    rng = np.random.default_rng(rng)
    gi = cell_groups(rc.ris, group)
    G = int(gi.max()) + 1
    P = training_patterns(G, kind, n_symbols)
    T = P.shape[0]
    n0 = 10 ** (-float(snr_db) / 10)
    C = rc.cascaded(t)                                                          # (K, R, M)
    Cg = np.zeros(C.shape[:2] + (G,), complex)
    np.add.at(Cg.transpose(2, 0, 1), gi, C.transpose(2, 0, 1))
    h = rc.direct_response(t)
    Psi = np.hstack([np.ones((T, 1)), P])                                       # (T, G + 1)
    theta = np.concatenate([h[..., None], Cg], axis=-1)                         # (K, R, G + 1)
    if kind == "dft":                                                           # Psi theta as an FFT
        Y = np.moveaxis(np.fft.fft(theta, n=T, axis=-1), -1, 0)
    else:
        Y = (Psi @ theta.reshape(-1, G + 1).T).reshape((T,) + theta.shape[:2])
    w = rng.standard_normal((2,) + Y.shape)
    Y = Y + np.sqrt(n0 / 2) * (w[0] + 1j * w[1])
    est = _least_squares(Psi, Y.reshape(T, -1), kind).reshape((G + 1,) + Y.shape[1:])
    est = np.moveaxis(est, 0, -1)                                               # (K, R, G + 1)
    if denoise:
        md = (0.07 / (rc.freqs[1] - rc.freqs[0])) if max_delay is None else float(max_delay)
        est = _denoise(est, rc.freqs, md)
    err = np.mean(np.abs(est - theta) ** 2) / max(np.mean(np.abs(theta) ** 2), 1e-300)
    return CascadedEstimate(direct=est[..., 0], cascaded=est[..., 1:], groups=gi, patterns=P, n0=n0,
                            nmse_db=float(10 * np.log10(err + 1e-300)), kind=kind)


# ---------------------------------------------------------------------------------------------
# beam training with a codebook
# ---------------------------------------------------------------------------------------------
def steering_codebook(ris, tx_position, n_azimuth: int = 16, n_elevation: int = 8,
                      max_angle_deg: float = 60.0, bits: int | None = None) -> np.ndarray:
    """``(C, M)`` far-field beams that turn the wave from ``tx_position`` towards a grid of
    ``n_azimuth x n_elevation`` directions in front of the surface (up to ``max_angle_deg`` off
    its normal), with ``bits``-bit phases (:meth:`propagon.ris.RIS.steer`)."""
    rot = ris.rotation
    u_i = np.asarray(tx_position, float) - ris.position
    u_i = u_i / np.linalg.norm(u_i)
    out = []
    surf = copy.copy(ris)
    for el in np.linspace(-max_angle_deg, max_angle_deg, int(n_elevation)):
        for az in np.linspace(-max_angle_deg, max_angle_deg, int(n_azimuth)):
            a, e = np.deg2rad(az), np.deg2rad(el)
            local = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            surf.steer(u_i, rot @ local, bits=bits)
            out.append(np.exp(1j * surf.phase))
    return np.array(out)


def sweep(rc: RISChannel, codebook, snr_db: float, t: int = 0, rng=None) -> tuple:
    """Beam sweep: one pilot symbol per codeword, the receiver keeps the codeword with the most
    measured power (summed over subcarriers and antennas).  Returns ``(best index, measured
    powers, true powers)``."""
    rng = np.random.default_rng(rng)
    n0 = 10 ** (-float(snr_db) / 10)
    V = np.asarray(codebook, complex)
    C = rc.cascaded(t)                                                          # (K, R, M)
    H = rc.direct_response(t)[None] + (C.reshape(-1, C.shape[-1]) @ V.T).T.reshape((V.shape[0],) + C.shape[:2])
    w = rng.standard_normal((2,) + H.shape)
    Y = H + np.sqrt(n0 / 2) * (w[0] + 1j * w[1])
    meas = np.mean(np.abs(Y) ** 2, axis=(1, 2))
    true = np.mean(np.abs(H) ** 2, axis=(1, 2))
    return int(np.argmax(meas)), meas, true


# ---------------------------------------------------------------------------------------------
# the surface in the loop
# ---------------------------------------------------------------------------------------------
@dataclass
class LoopResult:
    """Per time step of :func:`run_loop`: ``snr_db`` with the configuration in use, ``ideal_db``
    with the best configuration for that instant, ``rate`` the spectral efficiency of the data
    (bit/s/Hz, Shannon on every subcarrier), ``net_rate`` after the training overhead."""

    times: np.ndarray
    snr_db: np.ndarray
    ideal_db: np.ndarray
    rate: np.ndarray
    net_rate: np.ndarray
    overhead: float
    updates: np.ndarray
    settings: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"mean_loss_db": float(np.mean(self.ideal_db - self.snr_db)),
                "rate": float(np.mean(self.rate)), "net_rate": float(np.mean(self.net_rate)),
                "overhead": self.overhead, "updates": int(np.sum(self.updates))}


def run_loop(rc: RISChannel, snr_db: float, period: int = 10, method: str = "estimate",
             bits: int | None = None, kind: str = "dft", group=(1, 1), n_symbols: int | None = None,
             codebook=None, symbols_per_step: int = 14, rng=None) -> LoopResult:
    """The receiver moves along the channel's track (one time step per entry of ``rc.times``,
    e.g. one slot) and the surface is reconfigured every ``period`` steps.

    ``method``: ``"ideal"`` (the best configuration for the step at which it is updated, no
    overhead), ``"estimate"`` (training of :func:`estimate_cascaded` with ``kind``, ``group`` and
    ``n_symbols`` at ``snr_db``, then :func:`configure`), ``"sweep"`` (one symbol per codeword of
    ``codebook``) or ``"fixed"`` (configured once, at the start, ideally).  The configuration is
    held until the next update while the receiver moves on.  Training takes its symbols from
    the update's step: the overhead is the training symbols over ``period * symbols_per_step``.
    """
    rng = np.random.default_rng(rng)
    T = rc.n_times
    n0 = 10 ** (-float(snr_db) / 10)
    snr = np.zeros(T)
    ideal = np.zeros(T)
    rate = np.zeros(T)
    upd = np.zeros(T, bool)
    v = None
    n_train = 0
    for i in range(T):
        best = configure(rc, i, bits=bits, sweeps=0)
        Hb = rc.response(best, i)
        ideal[i] = 10 * np.log10(np.mean(np.abs(Hb) ** 2) / n0)
        if v is None or (method != "fixed" and i % int(period) == 0):
            upd[i] = True
            if method in ("ideal", "fixed"):
                v = best
            elif method == "estimate":
                e = estimate_cascaded(rc, snr_db, i, kind=kind, group=group, n_symbols=n_symbols, rng=rng)
                v = e.configure(bits=bits)
                n_train = e.n_symbols
            elif method == "sweep":
                if codebook is None:
                    raise ValueError("method='sweep' needs a codebook (steering_codebook)")
                j, _, _ = sweep(rc, codebook, snr_db, i, rng=rng)
                v = np.asarray(codebook)[j]
                n_train = len(codebook)
            else:
                raise ValueError("method must be 'ideal', 'fixed', 'estimate' or 'sweep'")
        H = rc.response(v, i)
        g = np.abs(H) ** 2
        snr[i] = 10 * np.log10(np.mean(g) / n0)
        rate[i] = float(np.mean(np.log2(1 + np.sum(g, axis=1) / n0)))
    overhead = 0.0 if method in ("ideal", "fixed") else min(1.0, n_train / (int(period) * symbols_per_step))
    return LoopResult(times=np.asarray(rc.times, float), snr_db=snr, ideal_db=ideal, rate=rate,
                      net_rate=rate * (1 - overhead), overhead=overhead, updates=upd,
                      settings={"period": int(period), "method": method, "bits": bits, "kind": kind,
                                "group": list(group), "n_symbols": n_train, "snr_db": float(snr_db)})
