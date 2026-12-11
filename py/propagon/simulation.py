"""Link-level channel generation: from layout to channel coefficients.

The pipeline follows TR 38.901 Sec. 7.5 / 7.6 and adds QuaDRiGa-style
*drifting*: every ray is anchored to a last-bounce scatterer (LBS) placed in
the 3-D scene, so delays, arrival angles, phases and Doppler shifts evolve
continuously and geometrically while the terminal moves along its track.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

import numpy as np

from .antenna import AntennaArray
from .clusters import ClusterSet, generate_clusters
from .geometry import SPEED_OF_LIGHT, angles_of, rotation_matrix, unit_vector, wavelength
from .layout import Receiver, Transmitter
from .random_fields import FieldBank
from .scenarios.tr38901 import LSP_NAMES, LinkParams, Scenario, get_scenario, o2i_loss

_erf = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    return 0.5 * (1.0 + np.asarray(_erf(np.asarray(x, dtype=float) / math.sqrt(2.0)), dtype=float))


def psd_sqrt(c: np.ndarray) -> np.ndarray:
    """Matrix square root of a correlation matrix, repairing it if not PSD."""
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-6, None)
    c2 = (v * w) @ v.T
    d = np.sqrt(np.diag(c2))
    c2 = c2 / np.outer(d, d)
    return np.linalg.cholesky(c2 + 1e-12 * np.eye(len(c2)))


# --------------------------------------------------------------------------- #
@dataclass
class Channel:
    """Channel of one TX-RX link over a track.

    Attributes
    ----------
    coeff : complex array ``(T, n_rx, n_tx, P)`` - path coefficients including
        path loss, shadowing, antenna patterns and polarisation.
    delays : float array ``(T, P)`` - absolute path delays in seconds.
    """

    coeff: np.ndarray
    delays: np.ndarray
    fc: float
    times: np.ndarray
    rx_positions: np.ndarray
    tx_position: np.ndarray
    state: str
    los: bool
    loss_db: np.ndarray
    lsp: dict
    path_info: dict = field(default_factory=dict)
    clusters: ClusterSet | None = None

    @property
    def n_snapshots(self):
        return self.coeff.shape[0]

    @property
    def n_paths(self):
        return self.coeff.shape[-1]

    @property
    def shape(self):
        return self.coeff.shape

    def frequency_response(self, bandwidth: float, n_subcarriers: int, snapshots=None,
                           excess_delay: bool = True):
        """Frequency response ``(T, F, n_rx, n_tx)`` over ``n_subcarriers`` across ``bandwidth``.

        With ``excess_delay`` the propagation delay of the first path is
        removed (sets the timing reference to the earliest arrival).
        """
        sel = slice(None) if snapshots is None else snapshots
        c = self.coeff[sel]
        tau = self.delays[sel]
        if excess_delay:
            tau = tau - tau.min(axis=-1, keepdims=True)
        f = (np.arange(n_subcarriers) - n_subcarriers / 2) * bandwidth / n_subcarriers
        ph = np.exp(-2j * np.pi * f[None, :, None] * tau[:, None, :])  # (T, F, P)
        return np.einsum("tusp,tfp->tfus", c, ph)

    def path_powers(self, snapshot: int = 0):
        """Power per path summed over all antenna pairs, linear."""
        return np.sum(np.abs(self.coeff[snapshot]) ** 2, axis=(0, 1))

    def received_power_db(self):
        """Mean received power per snapshot (average over antenna pairs) in dB."""
        p = np.mean(np.sum(np.abs(self.coeff) ** 2, axis=-1), axis=(1, 2))
        return 10 * np.log10(p + 1e-300)

    def rms_delay_spread(self, snapshot: int = 0):
        p = self.path_powers(snapshot)
        t = self.delays[snapshot]
        p = p / p.sum()
        m = np.sum(p * t)
        return float(np.sqrt(np.sum(p * (t - m) ** 2)))

    def impulse_response(self, sample_rate: float, n_taps: int, snapshot: int = 0):
        """Band-limited (sinc) tapped delay line ``(n_rx, n_tx, n_taps)``."""
        tau = self.delays[snapshot] - self.delays[snapshot].min()
        k = np.arange(n_taps)
        s = np.sinc(k[None, :] - tau[:, None] * sample_rate)  # (P, taps)
        return np.einsum("usp,pk->usk", self.coeff[snapshot], s)

    def save(self, path: str):
        np.savez_compressed(path, coeff=self.coeff, delays=self.delays, fc=self.fc,
                            times=self.times, rx_positions=self.rx_positions,
                            tx_position=self.tx_position, loss_db=self.loss_db)


# --------------------------------------------------------------------------- #
class Simulation:
    """Generate channels for a scenario.

    Parameters
    ----------
    scenario: scenario name (``"UMa"``, ``"UMi"``, ``"RMa"``, ``"InH"``) or object.
    fc: carrier frequency in Hz.
    seed: master seed; the same seed and layout reproduce the same channels.
    spherical_waves: use exact element-wise path lengths at the receiver
        (and for the LOS path at both ends) instead of the plane-wave
        approximation. Needed for near-field / extremely large arrays.
    """

    def __init__(self, scenario="UMa", fc: float = 3.5e9, seed: int | None = None,
                 spherical_waves: bool = False):
        self.scenario: Scenario = get_scenario(scenario)
        self.fc = float(fc)
        self.seed = seed
        self.spherical_waves = spherical_waves
        self.fields = FieldBank(seed)

    @property
    def fc_ghz(self):
        return self.fc / 1e9

    # ------------------------------------------------------------------ #
    def _link_rng(self, tx: Transmitter, rx: Receiver) -> np.random.Generator:
        keys = [zlib.crc32(repr(tx.key).encode()),
                zlib.crc32(repr(tuple(np.round(rx.track.positions[0], 3))).encode()),
                zlib.crc32(rx.name.encode())]
        return np.random.default_rng(np.random.SeedSequence(
            [0 if self.seed is None else self.seed] + keys))

    def large_scale(self, tx: Transmitter, rx: Receiver, rng=None) -> dict:
        """LOS state, link parameters, LSPs and total loss along the track."""
        sc = self.scenario
        rng = rng or self._link_rng(tx, rx)
        P = rx.track.positions
        d = tx.position[None] - P
        d2d = np.hypot(d[:, 0], d[:, 1])
        d3d = np.linalg.norm(d, axis=1)
        h_bs = float(tx.position[2])
        h_ut = P[:, 2]

        indoor = bool(rx.indoor) and not sc.indoor
        if indoor:
            d_in = rx.d2d_in
            if d_in is None:
                dmax = 10.0 if sc.name == "RMa" else 25.0
                d_in = float(min(rng.uniform(0, dmax), rng.uniform(0, dmax)))
        else:
            d_in = 0.0
        d2d_out0 = max(d2d[0] - d_in, 0.0)
        p_los = float(sc.los_probability(d2d_out0, h_ut[0], h_bs=h_bs))
        g = self.fields.get(("los", tx.key), sc.los_corr_dist)(P[0])
        los = bool(_norm_cdf(g) < p_los)
        state = "O2I" if indoor else ("LOS" if los else "NLOS")
        params = sc.params(state, self.fc_ghz, float(d2d[0]), float(h_ut[0]), h_bs)

        xi = np.stack([self.fields.get(("lsp", tx.key, state, n), params.corr_dist[n])(P)
                       for n in LSP_NAMES], axis=-1)
        x = xi @ psd_sqrt(params.corr).T  # (T, 7)
        lsp = {}
        for i, n in enumerate(LSP_NAMES[2:], start=2):
            v = 10 ** (params.mu[n] + params.sigma[n] * x[0, i])
            if n in ("ASD", "ASA"):
                v = min(v, 104.0)
            if n in ("ZSD", "ZSA"):
                v = min(v, 52.0)
            lsp[n] = float(v)
        lsp["K"] = float(params.mu["K"] + params.sigma["K"] * x[0, 1]) if state == "LOS" else -np.inf

        u_env = rng.random(2)
        pl, sf_sigma = sc.pathloss(d2d, d3d, h_bs, h_ut, self.fc_ghz, los, u_env=u_env)
        sf = sf_sigma * x[:, 0]
        lsp["SF"] = float(sf[0])
        loss = pl - sf  # SF is a power gain: positive SF means a stronger link
        if indoor:
            loss = loss + o2i_loss(self.fc_ghz, rx.high_loss, d_in, rng)
        return dict(state=state, los=los, params=params, lsp=lsp, loss_db=np.asarray(loss),
                    pathloss_db=np.asarray(pl), d2d=d2d, d3d=d3d, d2d_in=d_in, p_los=p_los,
                    o2i=indoor)

    # ------------------------------------------------------------------ #
    def run(self, tx: Transmitter, rx: Receiver, max_chunk: int = 4_000_000) -> Channel:
        """Generate the channel between ``tx`` and ``rx`` over the whole track."""
        rng = self._link_rng(tx, rx)
        ls = self.large_scale(tx, rx, rng)
        params: LinkParams = ls["params"]
        P = rx.track.positions
        T = len(P)
        p0 = P[0]
        dvec = tx.position - p0
        tz, tp = angles_of(-dvec)  # departure (tx -> rx)
        rz, rp = angles_of(dvec)   # arrival (rx -> tx)
        los_angles = dict(aod=np.rad2deg(tp), zod=np.rad2deg(tz),
                          aoa=np.rad2deg(rp), zoa=np.rad2deg(rz))
        cl = generate_clusters(params, ls["lsp"], ls["state"] == "LOS", los_angles,
                               ls["o2i"], rng)

        lam = wavelength(self.fc)
        k0 = 2 * np.pi / lam
        tx_arr: AntennaArray = tx.array.with_fc(self.fc)
        rx_arr: AntennaArray = rx.array.with_fc(self.fc)
        R_tx = rotation_matrix(*tx.orientation)
        R_rx = rotation_matrix(*rx.track.orientations.T)  # (T, 3, 3)
        E_tx = tx_arr.positions_gcs(R_tx)                 # (S, 3)
        E_rx = rx_arr.positions_gcs(R_rx)                 # (T, U, 3)
        U, S = rx_arr.n_elements, tx_arr.n_elements

        # ---- NLOS rays: scatterer geometry ---------------------------------
        n, M = cl.aod.shape
        R = n * M
        uA0 = unit_vector(np.deg2rad(cl.zoa), np.deg2rad(cl.aoa)).reshape(R, 3)
        uD = unit_vector(np.deg2rad(cl.zod), np.deg2rad(cl.aod)).reshape(R, 3)
        tau_r = cl.ray_delays.reshape(R)
        d0 = np.linalg.norm(dvec)
        L = d0 + SPEED_OF_LIGHT * tau_r
        r = (L ** 2 - d0 ** 2) / (2 * np.maximum(L - uA0 @ dvec, 1e-9))
        r = np.clip(r, self.scenario.r_min_scatterer, None)
        scat = p0[None] + r[:, None] * uA0                 # (R, 3) last-bounce scatterers
        group = cl.ray_group.reshape(R)
        amp_r = np.sqrt(cl.ray_powers().reshape(R))
        k_lin = cl.k_factor
        amp_r = amp_r * np.sqrt(1.0 / (k_lin + 1.0))

        # Tx side (time invariant)
        ftt, ftp = tx_arr.field_gcs(uD, R_tx)              # (R, S)
        tx_ph = np.exp(1j * k0 * uD @ E_tx.T)              # (R, S)
        ph = np.exp(1j * cl.phases.reshape(R, 4))
        ik = 1.0 / np.sqrt(cl.xpr.reshape(R))
        g_t = (ph[:, 0, None] * ftt + ik[:, None] * ph[:, 1, None] * ftp) * tx_ph
        g_p = (ik[:, None] * ph[:, 2, None] * ftt + ph[:, 3, None] * ftp) * tx_ph

        n_p = cl.n_paths + (1 if k_lin > 0 else 0)
        off = 1 if k_lin > 0 else 0
        coeff = np.zeros((T, U, S, n_p), dtype=complex)
        delays = np.zeros((T, n_p))
        members = [np.flatnonzero(group == p) for p in range(cl.n_paths)]

        step = max(1, int(max_chunk // max(R * U * (3 if self.spherical_waves else 1), 1)))
        for t0 in range(0, T, step):
            ts = slice(t0, min(T, t0 + step))
            v = scat[None] - P[ts, None, :]                # (t, R, 3)
            dist = np.linalg.norm(v, axis=-1)
            uA = v / dist[..., None]
            drift = dist - r[None]                         # path length change
            frt, frp = rx_arr.field_gcs(uA, R_rx[ts, None])   # (t, R, U)
            if self.spherical_waves:
                du = np.linalg.norm(v[:, :, None, :] - E_rx[ts, None], axis=-1)  # (t,R,U)
                rx_ph = np.exp(-1j * k0 * (du - dist[..., None]))
            else:
                rx_ph = np.exp(1j * k0 * np.einsum("trk,tuk->tru", uA, E_rx[ts]))
            common = (amp_r[None] * np.exp(-1j * k0 * drift))[..., None] * rx_ph
            a_t = frt * common
            a_p = frp * common
            for p, idx in enumerate(members):
                coeff[ts, :, :, p + off] = (np.einsum("tru,rs->tus", a_t[:, idx], g_t[idx])
                                            + np.einsum("tru,rs->tus", a_p[:, idx], g_p[idx]))
                delays[ts, p + off] = (d0 + SPEED_OF_LIGHT * tau_r[idx][None]
                                       + drift[:, idx]).mean(axis=1) / SPEED_OF_LIGHT

        # ---- LOS path -------------------------------------------------------
        if k_lin > 0:
            v = tx.position[None] - P                        # (T, 3)
            dist = np.linalg.norm(v, axis=1)
            uA = v / dist[:, None]
            frt, frp = rx_arr.field_gcs(uA, R_rx)            # (T, U)
            ftt_l, ftp_l = tx_arr.field_gcs(-uA, R_tx)       # (T, S)
            pol = frt[:, :, None] * ftt_l[:, None] - frp[:, :, None] * ftp_l[:, None]
            if self.spherical_waves:
                pt = tx.position[None, None, None] + E_tx[None, None]       # (1,1,S,3)
                pr = P[:, None, None] + E_rx[:, :, None]                    # (T,U,1,3)
                lens = np.linalg.norm(pt - pr, axis=-1)                    # (T,U,S)
                phase = np.exp(-1j * k0 * lens)
            else:
                phase = (np.exp(-1j * k0 * dist)[:, None, None]
                         * np.exp(1j * k0 * np.einsum("tk,tuk->tu", uA, E_rx))[:, :, None]
                         * np.exp(1j * k0 * np.einsum("tk,sk->ts", -uA, E_tx))[:, None, :])
            coeff[..., 0] = np.sqrt(k_lin / (k_lin + 1.0)) * pol * phase
            delays[:, 0] = dist / SPEED_OF_LIGHT

        # ---- large-scale fading and port mapping ---------------------------
        coeff *= (10 ** (-ls["loss_db"] / 20))[:, None, None, None]
        W_tx, W_rx = tx_arr.port_weights(), rx_arr.port_weights()
        if W_tx is not None:
            coeff = np.einsum("tusp,sb->tubp", coeff, W_tx)
        if W_rx is not None:
            coeff = np.einsum("tusp,ua->tasp", coeff, W_rx)

        # ---- path metadata at the reference position ----------------------
        pw = np.array([cl.ray_powers().reshape(R)[idx].sum() for idx in members]) / (k_lin + 1)
        info = dict(
            power=pw,
            aoa=np.array([_circ_mean(cl.aoa.reshape(R)[idx]) for idx in members]),
            aod=np.array([_circ_mean(cl.aod.reshape(R)[idx]) for idx in members]),
            zoa=np.array([cl.zoa.reshape(R)[idx].mean() for idx in members]),
            zod=np.array([cl.zod.reshape(R)[idx].mean() for idx in members]),
            scatterers=scat,
        )
        if k_lin > 0:
            for key, val in (("power", k_lin / (k_lin + 1)), ("aoa", los_angles["aoa"]),
                             ("aod", los_angles["aod"]), ("zoa", los_angles["zoa"]),
                             ("zod", los_angles["zod"])):
                info[key] = np.concatenate([[val], info[key]])
        return Channel(coeff=coeff, delays=delays, fc=self.fc, times=rx.track.times,
                       rx_positions=P, tx_position=tx.position, state=ls["state"],
                       los=ls["los"], loss_db=ls["loss_db"], lsp=ls["lsp"],
                       path_info=info, clusters=cl)

    def run_many(self, txs, rxs):
        """Channels for every TX-RX pair: ``result[i_rx][i_tx]``."""
        return [[self.run(tx, rx) for tx in txs] for rx in rxs]


def _circ_mean(deg):
    a = np.deg2rad(deg)
    return float(np.rad2deg(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))
