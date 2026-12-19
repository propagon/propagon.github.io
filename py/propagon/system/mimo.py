"""Downlink SU/MU-MIMO with reciprocity CSI (Propagon System 1.2, System 2.0 module 2).

:class:`MUMIMOSimulation` extends :class:`~propagon.system.SystemSimulation`
to multi-user MIMO in the downlink, the transmission scheme of the 3GPP
IMT-2020 self-evaluation of massive MIMO (TR 37.910 Clause 5.4: up to 12 MU
layers, up to 4 SU layers for 4-antenna UEs, PRB bundling of 4 PRBs, SRS
reciprocity in TDD, proportional fair scheduling, MMSE-IRC receivers):

* **Frame.** A TDD pattern such as ``"DDDSU"``: D and S slots carry the
  PDSCH, the U slot carries no downlink; HARQ feedback goes in the first U
  slot at least ``harq_k1`` slots after the PDSCH and the retransmission in
  the first D or S slot after it ("the next available UL slot" / "the next
  available DL slot after receiving NACK" of the 3GPP assumptions).
* **CSI.** Every ``srs_period`` slots (default in the S slot's uplink
  symbols) every UE sounds its antennas; the gNB estimates the channel of
  every UE antenna and TXRU with the error of a DFT-based SRS estimator:
  error variance (N + I) / (P_RE G) per coefficient, with P_RE the SRS power
  per port and resource element (open-loop power control of TS 38.213
  Clause 7.3.1 over the sounded band, ``p0_dbm`` and ``alpha``), N the noise
  and I the SRS of the users of all other cells per resource element, and
  the processing gain G = (SRS symbols) / (comb x CP fraction) of a delay
  window as long as the cyclic prefix. The estimate is used ``srs_delay``
  slots later and ages with the channel until the next one. Interference
  plus noise per RBG comes from CSI-IM measurements every ``csi_period``
  slots (the other cells' actual transmissions), reported ``csi_delay``
  slots later. ``csi="ideal"``: the current channel without error.
* **Precoding.** Per RBG (one precoder per bundle) the gNB takes every UE's
  dominant eigenmodes of the estimated channel (``rank`` modes) and computes
  regularized zero forcing over the stacked modes of all co-scheduled UEs,
  W = H^H (H H^H + diag(Lambda sigma^2 / P))^-1, columns normalized, equal
  power per layer (``precoder="zf"``: no regularization).
* **Scheduling.** Proportional fair (or max-rate) greedy pairing per RBG:
  starting from the HARQ retransmissions, add the UE (with its MU rank,
  ``mu_max_rank``) that increases the sum of PF metrics most, with the
  layer SINRs the gNB predicts from its estimates, until no UE helps or
  ``max_layers`` (``max_users``) is reached; compare with the best single
  UE at its SU rank (rank adaptation up to ``su_max_rank`` from the
  estimated eigenvalues) and keep the better (SU/MU switching). A UE has one
  rank in a slot, so a UE that is SU on one RBG and MU on another uses its
  MU rank on both. Only the ``candidates`` UEs with the best SU metric per
  RBG are tried.
* **Link adaptation.** One transport block per UE over its RBGs and layers
  (one codeword up to 4 layers), MCS from the predicted layer SINRs plus the
  outer-loop offset, BLER from the abstraction over all layers and resource
  blocks, chase combining over retransmissions with the same rank and RBG
  count.
* **Receiver.** Per resource block MMSE-IRC with the actual channels: the
  own layers, the co-scheduled UEs' layers of the serving cell and the
  layers of the ``n_links - 1`` strongest other cells with their actual
  precoders, the remaining cells as white interference, plus noise: layer
  SINR p g^H A^-1 g / (1 - p g^H A^-1 g) with A the total covariance.

Not modelled: DMRS-based channel estimation at the UE (the receiver knows
its channels and covariance), CSI-RS beam management, codebook (Type I/II)
feedback, uplink data, two codewords (more than 4 layers per UE), SRS
antenna switching (``srs_ports`` fewer than the UE antennas sounds only the
first antennas), and the SRS capacity limit (every UE sounds every period).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .simulation import SimulationResult, SystemSimulation, _Buffers, _TB

__all__ = ["MUMIMOSimulation", "frame_timing"]

#: cyclic-prefix share of an OFDM symbol (normal CP, 144 / 2048 samples)
CP_FRACTION = 144.0 / 2048.0


@dataclass(eq=False)
class _LTB(_TB):
    rank: int = 1
    layers: dict | None = None


def frame_timing(frame: str | None, n_slots: int, k1: int = 1, rtt: int = 8):
    """Slot kinds and HARQ timing of a TDD ``frame`` pattern (e.g. ``"DDDSU"``)
    repeated over ``n_slots``: returns (dl (n_slots,) bool, due (n_slots,) int),
    ``due[n]`` = slot of the retransmission of a PDSCH sent in slot ``n`` (the
    first D/S slot after the first U slot at least ``k1`` slots later). No
    frame: every slot is DL and ``due = n + rtt``."""
    n = np.arange(n_slots)
    if not frame:
        return np.ones(n_slots, bool), n + int(rtt)
    f = frame.upper()
    if set(f) - set("DSU") or "U" not in f or not set(f) & set("DS"):
        raise ValueError("frame must use D, S and U and contain U and D or S slots")
    P = len(f)
    kind = np.array([f[i % P] for i in range(n_slots + 3 * P)])
    dl = np.isin(kind, ["D", "S"])
    due = np.empty(n_slots, int)
    for i in range(n_slots):
        j = i + max(int(k1), 1)
        while kind[j] != "U":
            j += 1
        j += 1
        while not dl[j]:
            j += 1
        due[i] = j
    return dl[:n_slots], due


@dataclass
class MUMIMOSimulation(SystemSimulation):
    """Downlink SU/MU-MIMO simulation (see the module docstring).

    Extra parameters: ``max_layers`` per cell and RBG (12), ``max_users`` per
    RBG (default: no limit beyond the layers), ``su_max_rank`` (4),
    ``mu_max_rank`` (2), ``precoder`` (``"rzf"`` or ``"zf"``), ``csi``
    (``"srs"`` or ``"ideal"``), ``srs_noise`` (False: aged SRS channels
    without estimation error), ``frame`` (TDD pattern, None = every slot
    DL with ``harq_rtt``), ``srs_period`` / ``srs_slot`` (slot of the period
    with the SRS; default the first S slot, else the first U slot) /
    ``srs_delay`` / ``srs_symbols`` / ``srs_comb`` / ``srs_ports`` /
    ``srs_power_control`` (False: full power), ``csi_period`` (CSI-IM),
    ``harq_k1``, ``candidates`` (UEs tried per RBG). The other parameters
    are those of :class:`SystemSimulation` (``direction`` must be ``"DL"``;
    ``scheduler`` ``"pf"`` or ``"max-rate"``). ``record_cells``: the result's
    ``grid[c]`` is (n_slots, n_rbg, max_layers), the UE of every layer."""
    max_layers: int = 12
    max_users: int | None = None
    su_max_rank: int = 4
    mu_max_rank: int = 2
    precoder: str = "rzf"
    csi: str = "srs"
    srs_noise: bool = True
    frame: str | None = "DDDSU"
    srs_period: int = 5
    srs_slot: int | None = None
    srs_delay: int = 1
    srs_symbols: int = 2
    srs_comb: int = 2
    srs_ports: int | None = None
    srs_power_control: bool = True
    srs_p0_dbm: float | None = None
    srs_alpha: float | None = None
    srs_gain_db: float | None = None
    srs_interference: str = "all"
    srs_estimator: str = "lmmse"
    csi_period: int = 5
    harq_k1: int = 1
    candidates: int = 8

    # ------------------------------------------------------------------ #
    def _setup(self):
        if self.direction.upper() != "DL":
            raise ValueError("MUMIMOSimulation is a downlink simulation")
        if self.csi not in ("srs", "ideal"):
            raise ValueError("csi must be 'srs' or 'ideal'")
        if self.precoder not in ("rzf", "zf"):
            raise ValueError("precoder must be 'rzf' or 'zf'")
        super()._setup()
        if self.sched.name not in ("proportional fair", "max rate"):
            raise ValueError("MUMIMOSimulation supports the 'pf' and 'max-rate' schedulers")
        U, C = len(self.lb.ues), self.lb.network.n_cells
        Nr, Nt = self.Nr, self.Nt
        self.Lmax = int(max(1, min(self.max_layers, Nt)))
        self.R4 = int(max(1, min(self.su_max_rank, Nr, Nt, self.spr * Nr, self.Lmax)))
        self.rmu = int(max(1, min(self.mu_max_rank, self.R4)))
        self.Umax = int(self.max_users or self.Lmax)
        self.dl, self.due = frame_timing(self.frame, self.n_slots, self.harq_k1, self.harq_rtt)
        f = (self.frame or "").upper()
        if self.srs_slot is not None:
            self.srs_slot_ = int(self.srs_slot) % int(self.srs_period)
        elif f:
            self.srs_slot_ = f.index("S") if "S" in f else f.index("U")
        else:
            self.srs_slot_ = 0
        # SRS power per UE (mW over the sounded band), estimation error per coefficient
        ports = int(self.srs_ports or Nr)
        self.srs_ports_ = max(1, min(ports, Nr))
        pl = self.pl_db
        if self.srs_power_control:
            p0 = self.p0_dbm if self.srs_p0_dbm is None else self.srs_p0_dbm
            al = self.alpha if self.srs_alpha is None else self.srs_alpha
            p_dbm = np.minimum(self.p_max_dbm, p0 + 10 * math.log10(2 ** self.mu * self.nprb) + al * pl)
        else:
            p_dbm = np.full(U, self.p_max_dbm)
        self.p_srs = 10 ** (p_dbm / 10)
        n_re = 12.0 * self.nprb
        serving = self.serving
        if self.srs_interference == "all":
            other = serving[:, None] != np.arange(C)[None]
        elif self.srs_interference == "other-sites":
            site = self.lb.network.site_of_cell
            other = site[serving][:, None] != site[None, :]
        elif self.srs_interference == "none":
            other = np.zeros((U, C), bool)
        else:
            raise ValueError("srs_interference must be 'all', 'other-sites' or 'none'")
        i_re = (self.p_srs[:, None] * self.g_lin * other).sum(0) / n_re                 # (C,) per RE
        p_re = self.p_srs / self.srs_ports_ * self.srs_comb / n_re                        # (U,) per port and RE
        gain = self.srs_symbols / (self.srs_comb * CP_FRACTION)
        if self.srs_gain_db is not None:
            gain = 10 ** (self.srs_gain_db / 10)
        self.srs_gain = gain
        self.srs_err = (self.n_bs[serving] / 12.0 + i_re[serving]) / (p_re * gain)       # (U,) per coefficient
        # spatial LMMSE (the gNB knows each UE's covariance from long-term SRS averages)
        self.srs_W = None
        self.srs_nmse = None
        if self.srs_estimator not in ("lmmse", "ls"):
            raise ValueError("srs_estimator must be 'lmmse' or 'ls'")
        if self.csi == "srs" and self.srs_noise:
            Rs = np.stack([self.pack.covariance(u, 0) for u in range(U)])                # (U, Nt, Nt)
            pw = np.real(np.trace(Rs, axis1=1, axis2=2)) / Nt
            if self.srs_estimator == "lmmse":
                Wl = Rs @ np.linalg.inv(Rs + self.srs_err[:, None, None] * np.eye(Nt))
                self.srs_W = np.swapaxes(Wl, -1, -2).astype(np.complex64)                 # row form: H_hat = Y W^T
                err = np.real(np.trace(Rs - Wl @ Rs, axis1=1, axis2=2)) / Nt
            else:
                err = self.srs_err
            self.srs_nmse = err / np.maximum(pw, 1e-300)
        self.beta = 1.0 / getattr(self.sched, "window", 100.0)

    # -- link adaptation lookup -------------------------------------------- #
    def _se(self, x_db):
        """Bits per resource element of one layer at SINR ``x_db`` (MCS table
        at the target BLER; below MCS 0 the rate falls with the SINR, see
        :meth:`SystemSimulation._rate_est`)."""
        x_db = np.asarray(x_db, float)
        i = np.searchsorted(self.lut_thr, x_db, side="right") - 1
        low = self.lut_se[0] * 10 ** (np.minimum(x_db - self.lut_thr[0], 0.0) / 10)
        low = np.where(x_db < self.lut_floor, 0.0, low)
        return np.where(i >= 0, self.lut_se[np.maximum(i, 0)], low)

    # -- CSI ------------------------------------------------------------------ #
    def _modes(self, Hs):
        """Dominant eigenmodes per user and RBG of the estimated serving
        channels ``Hs`` (U, S, Nr', Nt): rows (U, K, R4, Nt), row i =
        sqrt(lambda_i / spr) v_i^H, and lambda (U, K, R4) (mean gain per
        resource block of mode i)."""
        U, S, Nr, Nt = Hs.shape
        K, spr, R4 = self.K, self.spr, min(self.R4, Hs.shape[2] * self.spr)
        X = Hs.reshape(U, K, spr * Nr, Nt).astype(np.complex128)
        m = spr * Nr
        if m <= Nt:
            G = X @ np.conj(np.swapaxes(X, -1, -2))
            lam, Uv = np.linalg.eigh(G)
            lam = np.maximum(lam[..., ::-1][..., :R4], 0.0)
            Uv = Uv[..., ::-1][..., :R4]
            V = np.conj(np.swapaxes(X, -1, -2)) @ Uv / np.sqrt(np.maximum(lam, 1e-300))[..., None, :]
        else:
            G = np.conj(np.swapaxes(X, -1, -2)) @ X
            lam, V = np.linalg.eigh(G)
            lam = np.maximum(lam[..., ::-1][..., :R4], 0.0)
            V = V[..., ::-1][..., :R4]
        rows = np.sqrt(lam / spr)[..., None] * np.conj(np.swapaxes(V, -1, -2))
        out = np.zeros((U, K, self.R4, Nt), np.complex64)
        out[:, :, :R4] = rows
        lm = np.zeros((U, K, self.R4))
        lm[:, :, :R4] = lam / spr
        return out, lm

    def _srs_estimate(self, H, rng):
        """SRS-based estimate of every user's serving channel (U, S, ports, Nt)."""
        Hs = H[:, 0, :, :self.srs_ports_, :]
        if self.csi == "srs" and self.srs_noise:
            sd = np.sqrt(self.srs_err / 2.0).astype(np.float32)[:, None, None, None]
            E = (rng.standard_normal(Hs.shape, np.float32) + 1j * rng.standard_normal(Hs.shape, np.float32)) * sd
            Hs = Hs + E.astype(np.complex64)
            if self.srs_W is not None:
                U, S, P, Nt = Hs.shape
                Hs = (Hs.reshape(U, S * P, Nt) @ self.srs_W).reshape(U, S, P, Nt)
        return Hs

    def _ranks(self, lam, sig2, olla):
        """Rank per user maximizing the predicted rate of eigen-beamforming
        with equal power per layer."""
        p = self.p_cell[self.serving][:, None, None]
        best = np.full(lam.shape[0], -1.0)
        rank = np.ones(lam.shape[0], int)
        for r in range(1, self.R4 + 1):
            snr = (p / r) * lam[..., :r] / sig2[..., None]
            rate = self._se(10 * np.log10(np.maximum(snr, 1e-30)) + olla[:, None, None]).sum((1, 2))
            better = rate > best * (1 + 1e-9)
            rank[better] = r
            best[better] = rate[better]
        return rank

    def _interference(self, H, W, Pw, act, users=None):
        """Interference plus noise per user and RBG (U, K): mean over the
        RBG's resource blocks and the UE antennas of the other cells' power
        (explicit links with their precoders ``W`` (C, K, Nt, Lmax) and layer
        powers ``Pw`` (C, K, Lmax); the other cells as large-scale power) plus
        noise. ``W=None``: every cell transmits with equal power over its
        ports."""
        U = H.shape[0] if users is None else len(users)
        users = np.arange(H.shape[0]) if users is None else np.asarray(users)
        K, spr, Nr = self.K, self.spr, self.Nr
        out = np.zeros((U, K))
        ci = self.links[users, 1:]                                                     # (U, L-1)
        for k in range(K):
            smp = slice(k * spr, (k + 1) * spr)
            Hi = H[users, 1:, smp]                                                     # (U, L-1, spr, Nr, Nt)
            if W is None:
                pw = (self.p_cell[ci] / self.Nt)[:, :, None]
                I = (pw * (np.abs(Hi) ** 2).sum((-1, -2))).sum(1)                       # (U, spr)
                a = np.ones(self.lb.network.n_cells)
            else:
                Wk = W[ci, k]                                                          # (U, L-1, Nt, Lmax)
                Z = Hi @ Wk[:, :, None]                                                # (U, L-1, spr, Nr, Lmax)
                I = np.einsum("ulsrm,ulm->us", np.abs(Z) ** 2, Pw[ci, k])
                a = act[:, k].astype(float)
            white = self.rx_res[users] @ a + self.n_ue[users]
            out[:, k] = I.mean(1) / Nr + white
        return out

    # -- precoding and predicted SINR ----------------------------------------- #
    def _rzf(self, A, valid, s2, p, lam_n):
        """RZF over the stacked effective rows with Gram matrix ``A`` (N, L, L):
        returns the effective gains G (N, L, L) (row = receiving layer, column
        = precoder, unit-norm columns), Minv and the column scaling."""
        N, L = valid.shape
        vv = valid[:, :, None] & valid[:, None, :]
        A = np.where(vv, A, 0.0).astype(np.complex128)
        dg = np.real(np.diagonal(A, axis1=1, axis2=2))
        if self.precoder == "zf":
            d = 1e-6 * np.maximum(dg.max(1, keepdims=True), 1e-300) * np.ones_like(dg)
        else:
            d = lam_n[:, None] * s2 / p[:, None]
        d = np.where(valid, d, 1.0)
        M = A.copy()
        idx = np.arange(L)
        M[:, idx, idx] += d
        Minv = np.linalg.inv(M)
        T = A @ Minv
        cn2 = np.real(np.sum(np.conj(Minv) * T, axis=1))
        c = np.where(valid, 1.0 / np.sqrt(np.maximum(cn2, 1e-300)), 0.0)
        G = T * c[:, None, :]
        return G, Minv, c

    def _predict(self, A, valid, s2, w, olla, p_cell, lam_n):
        """Predicted per-layer SINR (N, L) and PF metric (N,) of N candidate
        sets (RZF, per-row SINR with the white interference ``s2``)."""
        G, Minv, c = self._rzf(A, valid, s2, p_cell, lam_n)
        p = (p_cell / np.maximum(lam_n, 1))[:, None]
        g2 = np.abs(G) ** 2
        g2 = np.where(valid[:, None, :], g2, 0.0)
        sig = np.real(np.diagonal(g2, axis1=1, axis2=2))
        intf = g2.sum(2) - sig
        sinr = np.where(valid, p * sig / (s2 + p * intf), 0.0)
        rate = np.where(valid, self._se(10 * np.log10(np.maximum(sinr, 1e-30)) + olla), 0.0)
        return sinr, (w * rate).sum(1), Minv, c

    # ------------------------------------------------------------------ #
    def run(self) -> SimulationResult:
        self._setup()
        lb, net = self.lb, self.lb.network
        U, C, K, S = len(lb.ues), net.n_cells, self.K, self.pack.S
        spr, R4, Lmax, rmu = self.spr, self.R4, self.Lmax, self.rmu
        rng = self.rng
        serving = self.serving
        users_of = [np.flatnonzero(serving == c) for c in range(C)]
        buf = _Buffers(self.pk, U) if self.pk is not None else None
        avg = np.full(U, 1.0)
        last = np.full(U, -1)
        olla = np.zeros(U)
        delivered = np.zeros(U)
        served = np.zeros(U, int)
        first_tx = np.zeros(U, int)
        first_nack = np.zeros(U, int)
        rbg_used = np.zeros(C)
        prb_used = np.zeros(C)
        slot_bits = np.zeros(self.n_slots)
        grid = {int(c): np.full((self.n_slots, K, Lmax), -1, np.int32) for c in self.record_cells}
        tb_log = {k: [] for k in ("ue", "cell", "slot", "mcs", "tbs", "n_prb", "sinr_db", "n_tx", "ok", "layers",
                                  "pred_db", "bits", "done")}
        pending: list[_LTB] = []
        hist_layers = np.zeros(Lmax + 1, int)
        hist_users = np.zeros(Lmax + 1, int)
        hist_rank = np.zeros(R4 + 1, int)
        dmrs_re, sched_prb = 0.0, 0.0
        p_cell = self.p_cell
        J = int(max(1, self.candidates))
        JR = J * R4
        B = C * K
        b_cell = np.repeat(np.arange(C), K)
        b_rbg = np.tile(np.arange(K), C)
        # initial CSI: SRS at t = 0, interference with every cell transmitting on all ports
        H = self.pack.at_fast(0.0)
        Hs = self._srs_estimate(H, rng)
        rows, lam = self._modes(Hs)
        sig2 = self._interference(H, None, None, None)
        rank = self._ranks(lam, sig2, olla)
        srs_q = deque()                     # (usable slot, rows, lam)
        im_q = deque()                      # (usable slot, sig2)
        for n in range(self.n_slots):
            t = n * self.slot_s
            is_dl = bool(self.dl[n])
            srs_now = (n % int(self.srs_period)) == self.srs_slot_
            if not is_dl and not srs_now:
                if buf is not None:
                    buf.arrive(t, self.drop_expired)
                continue
            H = self.pack.at_fast(t)
            if srs_now and self.csi == "srs":
                Hs = self._srs_estimate(H, rng)
                srs_q.append((n + int(self.srs_delay), *self._modes(Hs)))
            while srs_q and srs_q[0][0] <= n:
                _, rows, lam = srs_q.popleft()
                rank = self._ranks(lam, sig2, olla)
            while im_q and im_q[0][0] <= n:
                _, sig2 = im_q.popleft()
                rank = self._ranks(lam, sig2, olla)
            if self.csi == "ideal":
                rows, lam = self._modes(H[:, 0, :, :self.srs_ports_, :])
                rank = self._ranks(lam, sig2, olla)
            if buf is not None:
                buf.arrive(t, self.drop_expired)
            if not is_dl:
                continue
            need = np.full(U, np.inf) if self.full else buf.unsent.copy()
            w = 1.0 / np.maximum(avg, 1e-9) if self.sched.name == "proportional fair" else np.ones(U)
            # ---- SU rate per user and RBG at its SU rank (eigen-beamforming) ----
            pr = (p_cell[serving] / rank)[:, None, None]
            snr = pr * lam / sig2[..., None]
            rmask = np.arange(R4)[None, None, :] < rank[:, None, None]
            su_rate = np.where(rmask, self._se(10 * np.log10(np.maximum(snr, 1e-30)) + olla[:, None, None]),
                               0.0).sum(2)                                              # (U, K) bits per RE
            # ---- HARQ retransmissions: forced members of their best RBGs ----
            forced_layers = np.zeros((C, K), int)
            forced_users = np.zeros((C, K), int)
            forced = {}                                             # (c, k) -> list of (u, rank)
            retx_users = set()
            due = [tb for tb in pending if tb.due <= n]
            due.sort(key=lambda tb: tb.first)
            retx_tbs = []
            for tb in due:
                if tb.u in retx_users:
                    tb.due = n + 1
                    continue
                ok = (forced_layers[tb.c] + tb.rank <= Lmax) & (forced_users[tb.c] < self.Umax)
                if ok.sum() < len(tb.rbgs):
                    tb.due = n + 1                                  # next DL slot
                    continue
                ks = np.flatnonzero(ok)
                ks = np.sort(ks[np.argsort(-su_rate[tb.u, ks], kind="stable")][:len(tb.rbgs)])
                tb.rbgs = ks
                forced_layers[tb.c, ks] += tb.rank
                forced_users[tb.c, ks] += 1
                for k in ks:
                    forced.setdefault((tb.c, int(k)), []).append((tb.u, tb.rank))
                retx_users.add(tb.u)
                retx_tbs.append(tb)
            # ---- candidates per RBG ----
            cu = np.full((B, J), -1)
            cr = np.zeros((B, J), int)
            cf = np.zeros((B, J), bool)
            for c in range(C):
                el = users_of[c]
                if el.size:
                    el = el[(need[el] > 0) & ~np.isin(el, list(retx_users))]
                for k in range(K):
                    b = c * K + k
                    fl = forced.get((c, k), [])
                    j = 0
                    for u, r in fl[:J]:
                        cu[b, j], cr[b, j], cf[b, j] = u, r, True
                        j += 1
                    if el.size and j < J:
                        sc = w[el] * su_rate[el, k]
                        top = el[np.argsort(-sc, kind="stable")[:J - j]]
                        top = top[su_rate[top, k] > 0]
                        cu[b, j:j + len(top)] = top
                        cr[b, j:j + len(top)] = np.minimum(rank[top], rmu)
            valid_c = cu >= 0
            if not valid_c.any():
                for tb in retx_tbs:
                    tb.due = n + 1
                self._end_slot(n, avg, np.zeros(U))
                continue
            cuz = np.maximum(cu, 0)
            rws = rows[cuz, b_rbg[:, None]]                                             # (B, J, R4, Nt)
            rws = np.where(valid_c[:, :, None, None], rws, 0)
            rf = rws.reshape(B, JR, self.Nt)
            Xg = rf @ np.conj(np.swapaxes(rf, -1, -2))                                  # (B, JR, JR)
            row_user = np.repeat(cu, R4, axis=1)                                         # (B, JR)
            ruz = np.maximum(row_user, 0)
            row_s2 = sig2[ruz, b_rbg[:, None]]
            row_w = w[ruz]
            row_ol = olla[ruz]
            pc_b = p_cell[b_cell]
            # ---- greedy PF pairing ----
            sel = np.full((B, Lmax), -1)
            nsel = np.zeros(B, int)
            member = np.zeros((B, J), bool)
            nus = np.zeros(B, int)
            for j in range(J):
                m = cf[:, j]
                if not m.any():
                    continue
                for i in range(R4):
                    mm = m & (i < cr[:, j])
                    sel[mm, nsel[mm]] = j * R4 + i
                    nsel[mm] += 1
                member[m, j] = True
                nus[m] += 1
            cur = np.zeros(B)
            has = nsel > 0
            if has.any():
                cur[has] = self._metric_of(Xg, sel, nsel, has, row_s2, row_w, row_ol, pc_b)[0]
            done = np.zeros(B, bool)
            while True:
                okc = valid_c & ~member & ~done[:, None] & (nsel[:, None] + cr <= Lmax) & (nus[:, None] < self.Umax)
                okc &= ~cf
                if not okc.any():
                    break
                bb, jj = np.nonzero(okc)
                N = len(bb)
                Ln = nsel[bb] + cr[bb, jj]
                Lc = int(Ln.max())
                idx = np.full((N, Lc), -1)
                base = sel[bb, :Lc]
                idx[:, :Lc] = base
                for i in range(R4):
                    put = i < cr[bb, jj]
                    pos = nsel[bb] + i
                    idx[put, pos[put]] = jj[put] * R4 + i
                met = self._metric_idx(Xg, bb, idx, row_s2, row_w, row_ol, pc_b)[0]
                M = np.full((B, J), -np.inf)
                M[bb, jj] = met
                jb = np.argmax(M, axis=1)
                mb = M[np.arange(B), jb]
                acc = np.isfinite(mb) & (mb > cur * (1 + 1e-9) + 1e-15)
                done |= ~acc
                if not acc.any():
                    break
                ab = np.flatnonzero(acc)
                ja = jb[ab]
                for i in range(R4):
                    put = i < cr[ab, ja]
                    a2 = ab[put]
                    sel[a2, nsel[a2]] = ja[put] * R4 + i
                    nsel[a2] += 1
                member[ab, ja] = True
                nus[ab] += 1
                cur[ab] = mb[ab]
            # ---- SU/MU switching: best single UE at its SU rank ----
            su_r = np.where(valid_c, rank[cuz], 0)
            su_m = np.where(valid_c & ~cf, row_w[:, ::R4] * su_rate[cuz, b_rbg[:, None]], -np.inf)
            free_b = ~cf.any(1)
            js = np.argmax(su_m, axis=1)
            ms = su_m[np.arange(B), js]
            sw = free_b & np.isfinite(ms) & (ms > cur * (1 + 1e-9)) & (su_r[np.arange(B), js] > cr[np.arange(B), js])
            bsw = np.flatnonzero(sw)
            if bsw.size:
                jsw = js[bsw]
                rsw = su_r[bsw, jsw]
                sel[bsw] = -1
                for i in range(R4):
                    put = i < rsw
                    sel[bsw[put], i] = jsw[put] * R4 + i
                nsel[bsw] = rsw
                member[bsw] = False
                member[bsw, jsw] = True
                nus[bsw] = 1
            # ---- one rank per UE: SU somewhere and MU elsewhere -> MU rank everywhere ----
            valid_s = sel >= 0
            sz_ = np.maximum(sel, 0)
            jj_, md_ = sz_ // R4, sz_ % R4
            uu_ = np.where(valid_s, cu[np.arange(B)[:, None], jj_], -1)
            cnt_bj = np.zeros((B, J), int)
            bi_ = np.broadcast_to(np.arange(B)[:, None], sel.shape)
            np.add.at(cnt_bj, (bi_[valid_s], jj_[valid_s]), 1)
            mk = cnt_bj > 0
            mn_r = np.full(U, R4 + 1)
            mx_r = np.zeros(U, int)
            np.minimum.at(mn_r, cu[mk], cnt_bj[mk])
            np.maximum.at(mx_r, cu[mk], cnt_bj[mk])
            down = mx_r > mn_r
            if retx_users:
                down[list(retx_users)] = False
            uz_ = np.maximum(uu_, 0)
            drop = valid_s & down[uz_] & (md_ >= mn_r[uz_])
            if drop.any():
                sel = np.where(drop, -1, sel)
                o_ = np.argsort(sel < 0, axis=1, kind="stable")
                sel = np.take_along_axis(sel, o_, 1)
                nsel = (sel >= 0).sum(1)
            # ---- finite buffers: keep a UE on its best RBGs until they carry its data ----
            if not self.full:
                ru_b = np.where(sel >= 0, row_user[np.arange(B)[:, None], np.maximum(sel, 0)], -1)
                for u in np.unique(ru_b[ru_b >= 0]):
                    u = int(u)
                    if u in retx_users or not np.isfinite(need[u]):
                        continue
                    c = int(serving[u])
                    bs = c * K + np.flatnonzero((ru_b[c * K:(c + 1) * K] == u).any(1))
                    if len(bs) <= 1:
                        continue
                    kk = b_rbg[bs]
                    r = int((ru_b[bs[0]] == u).sum())
                    cap = su_rate[u, kk] * min(r, rank[u]) / max(rank[u], 1) * self.re_per_prb * self.rbg_prb[kk]
                    o = np.argsort(-cap, kind="stable")
                    n_keep = int(np.searchsorted(np.cumsum(cap[o]), need[u]) + 1)
                    for b in bs[o[n_keep:]]:
                        keep = ru_b[b] != u
                        s_ = sel[b][keep]
                        sel[b] = np.r_[s_, np.full(Lmax - len(s_), -1)]
                        nsel[b] = int((sel[b] >= 0).sum())
                        ru_b[b] = np.r_[ru_b[b][keep], np.full(Lmax - len(s_), -1)]
            # ---- final precoders and predicted SINRs ----
            has = nsel > 0
            Wall = np.zeros((C, K, self.Nt, Lmax), np.complex64)
            Pall = np.zeros((C, K, Lmax))
            own = np.full((C, K, Lmax), -1)
            est = np.zeros((B, Lmax))
            if has.any():
                hb = np.flatnonzero(has)
                sinr, _, Minv, cc = self._metric_of(Xg, sel, nsel, has, row_s2, row_w, row_ol, pc_b, full=True)
                Lc = sinr.shape[1]
                est[hb, :Lc] = sinr
                idxz = np.maximum(sel[hb, :Lc], 0)
                Rsel = rf[hb[:, None], idxz]                                            # (n, Lc, Nt)
                Rsel = np.where((sel[hb, :Lc] >= 0)[:, :, None], Rsel, 0)
                Wb = np.conj(np.swapaxes(Rsel, -1, -2)) @ Minv * cc[:, None, :]         # (n, Nt, Lc)
                cb, kb = b_cell[hb], b_rbg[hb]
                Wall[cb, kb, :, :Lc] = Wb.astype(np.complex64)
                Pall[cb, kb, :Lc] = np.where(sel[hb, :Lc] >= 0, (p_cell[cb] / nsel[hb])[:, None], 0.0)
                own[cb, kb, :Lc] = np.where(sel[hb, :Lc] >= 0, row_user[hb[:, None], idxz], -1)
            act = (own >= 0).any(2)                                                      # (C, K)
            # ---- new transport blocks ----
            new_tbs: list[_LTB] = []
            for tb in retx_tbs:
                new_tbs.append(tb)
            sched_u = np.unique(own[own >= 0])
            for u in sched_u:
                u = int(u)
                if u in retx_users:
                    continue
                c = int(serving[u])
                ks = np.flatnonzero((own[c] == u).any(1))
                r = int((own[c, ks[0]] == u).sum())
                vals = np.concatenate([est[c * K + k][own[c, k] == u] for k in ks])
                n_prb = int(self.rbg_prb[ks].sum())
                mcs, tbs, e_db = self.ab.select_mcs(vals, n_prb, self.target_bler, olla[u], layers=r,
                                                    max_bits=None if self.full else need[u])
                if tbs <= 0:
                    continue
                bits = float(tbs) if self.full else float(min(tbs, need[u]))
                segs = None
                if not self.full:
                    segs, bits = buf.take(u, bits, need)
                tb = _LTB(u, c, mcs, tbs, n_prb, ks, segs, bits, n, rank=r)
                tb._pred = e_db - olla[u]
                new_tbs.append(tb)
            # ---- statistics ----
            rbg_used += act.mean(1)
            prb_used += (act * self.rbg_prb[None, :]).sum(1) / self.nprb
            for c, g in grid.items():
                g[n] = own[c]
            nl = nsel[has]
            np.add.at(hist_layers, nl, 1)
            o_s = np.sort(own.reshape(B, Lmax), axis=1)
            n_us = ((o_s[:, 1:] != o_s[:, :-1]) & (o_s[:, 1:] >= 0)).sum(1) + (o_s[:, 0] >= 0)
            np.add.at(hist_users, n_us[n_us > 0], 1)
            prb_b = self.rbg_prb[b_rbg[has]]
            dmrs_re += float(np.sum(np.where(nl > 6, 24.0, 12.0) * prb_b))
            sched_prb += float(prb_b.sum())
            # ---- physical layer: actual SINR per layer and resource block ----
            if new_tbs:
                self._actual_sinr(H, Wall, Pall, own, act, new_tbs)
            # ---- CSI-IM measurement ----
            if n % int(self.csi_period) == 0:
                im_q.append((n + int(self.csi_delay), self._interference(H, Wall, Pall, act)))
            # ---- decoding, HARQ, outer loop ----
            got = np.zeros(U)
            for tb in new_tbs:
                s_new = np.asarray(tb._sinr, float)
                tb.acc = s_new if tb.acc is None else tb.acc + s_new
                tb.tx += 1
                m = self.ab.mcs[tb.mcs]
                eff = self.ab.effective_sinr(tb.acc, m.qm)
                p_err = float(self.ab.bler(eff, tb.mcs, tb.tbs, self.ab.n_re(tb.n_prb) * tb.rank))
                ack = rng.random() >= p_err
                u = tb.u
                if tb.tx == 1:
                    first_tx[u] += 1
                    first_nack[u] += not ack
                    hist_rank[tb.rank] += 1
                    if ack or tb.mcs > self.ab.mcs[0].index:
                        olla[u] = self.olla.update(olla[u], ack)
                    served[u] += 1
                    last[u] = n
                    tb._eff1 = eff
                if ack:
                    got[u] += tb.bits
                    if tb.segs is not None:
                        buf.acked(u, tb.segs, t + self.slot_s)
                    if tb in pending:
                        pending.remove(tb)
                    self._log_l(tb_log, tb, eff, True, n)
                elif tb.tx >= self.harq_max_tx:
                    if tb.segs is not None:
                        buf.failed(u, tb.segs)
                    if tb in pending:
                        pending.remove(tb)
                    self._log_l(tb_log, tb, eff, False, n)
                else:
                    tb.due = int(self.due[n])
                    if tb not in pending:
                        pending.append(tb)
            delivered += got
            slot_bits[n] = got.sum()
            avg = (1 - self.beta) * avg + self.beta * got
        res_pk = buf.result() if buf is not None else None
        tb = {k: np.array(v) for k, v in tb_log.items()}
        n_dl = int(self.dl.sum())
        cfg = dict(scheduler=self.sched.name, abstraction=type(self.ab).__name__, scs=self.scs_, n_prb=self.nprb,
                   rbg=int(self.rbg_prb[0]), n_rbg=self.K, n_links=self.L, Nr=self.Nr, Nt=self.Nt,
                   csi=self.csi, csi_delay=self.csi_delay, harq_max_tx=self.harq_max_tx, full_buffer=self.full,
                   tb_in_flight=len(pending), bandwidth_hz=float(net.cells[0].bandwidth), n_cells=C,
                   attach=self.attach, frame=self.frame, dl_slots=n_dl, max_layers=Lmax, su_max_rank=self.R4,
                   mu_max_rank=rmu, precoder=self.precoder, re_per_prb=int(self.ab.n_re(1)))
        mimo = dict(layers_hist=hist_layers, users_hist=hist_users, rank_hist=hist_rank,
                    dmrs_re_per_prb=dmrs_re / max(sched_prb, 1.0),
                    srs_nmse_db=(None if self.srs_nmse is None else
                                 np.percentile(10 * np.log10(np.maximum(self.srs_nmse, 1e-30)), [10, 50, 90])),
                    srs_gain_db=float(10 * np.log10(self.srs_gain)))
        out = SimulationResult("DL", self.n_slots, self.slot_s, serving.copy(), delivered, served, first_tx,
                               first_nack, olla, tb, res_pk, rbg_used / max(n_dl, 1), slot_bits, cfg, grid,
                               prb_used / max(n_dl, 1))
        out.mimo = mimo
        return out

    def _end_slot(self, n, avg, got):
        avg *= (1 - self.beta)

    # -- helpers ------------------------------------------------------------- #
    def _metric_idx(self, Xg, bb, idx, row_s2, row_w, row_ol, pc_b, full=False):
        """Predicted SINRs and PF metric of the row sets ``idx`` (N, L) (-1 =
        unused) of the problems ``bb``."""
        valid = idx >= 0
        iz = np.maximum(idx, 0)
        A = Xg[bb[:, None, None], iz[:, :, None], iz[:, None, :]]
        s2 = np.where(valid, row_s2[bb[:, None], iz], 1.0)
        w = np.where(valid, row_w[bb[:, None], iz], 0.0)
        ol = np.where(valid, row_ol[bb[:, None], iz], 0.0)
        lam_n = valid.sum(1)
        sinr, met, Minv, c = self._predict(A, valid, s2, w, ol, pc_b[bb], lam_n)
        if full:
            return sinr, met, Minv, c
        return met, sinr

    def _metric_of(self, Xg, sel, nsel, mask, row_s2, row_w, row_ol, pc_b, full=False):
        bb = np.flatnonzero(mask)
        Lc = int(max(nsel[bb].max(), 1))
        idx = sel[bb, :Lc]
        if full:
            return self._metric_idx(Xg, bb, idx, row_s2, row_w, row_ol, pc_b, full=True)
        return self._metric_idx(Xg, bb, idx, row_s2, row_w, row_ol, pc_b)

    def _actual_sinr(self, H, Wall, Pall, own, act, tbs):
        """MMSE-IRC SINR of every layer and resource block of the transport
        blocks ``tbs`` with the actual channels; sets ``tb._sinr`` (rank x
        resource blocks, flattened)."""
        spr = self.spr
        pu, pk = [], []
        for tb in tbs:
            for k in tb.rbgs:
                pu.append(tb.u)
                pk.append(int(k))
        pu, pk = np.array(pu), np.array(pk)
        smp = pk[:, None] * spr + np.arange(spr)                                     # (P, spr)
        L = self.L
        Hp = H[pu[:, None, None], np.arange(L)[None, :, None], smp[:, None, :]]      # (P, L, spr, Nr, Nt)
        cl = self.links[pu]                                                          # (P, L)
        Wp = Wall[cl, pk[:, None]]                                                   # (P, L, Nt, Lmax)
        Pp = Pall[cl, pk[:, None]].astype(np.float32)                               # (P, L, Lmax)
        Z = Hp @ Wp[:, :, None]                                                      # (P, L, spr, Nr, Lmax)
        A = np.einsum("plsrm,plm,plsqm->psrq", Z, Pp, np.conj(Z))
        a_s = np.repeat(act, spr, axis=1).astype(float)                              # (C, S)
        white = np.einsum("pc,pcs->ps", self.rx_res[pu], a_s[:, smp].transpose(1, 0, 2)) + self.n_ue[pu][:, None]
        idx = np.arange(self.Nr)
        A[:, :, idx, idx] += white[:, :, None]
        Z0 = Z[:, 0]                                                                 # (P, spr, Nr, Lmax)
        X = np.linalg.solve(A.astype(np.complex128), Z0.astype(np.complex128))
        q = np.real(np.sum(np.conj(Z0) * X, axis=2))                                 # (P, spr, Lmax)
        p0 = Pp[:, 0][:, None, :]
        pq = np.clip(p0 * q, 0.0, 1.0 - 1e-12)
        sinr = pq / (1.0 - pq)
        mine = own[cl[:, 0], pk] == pu[:, None]                                       # (P, Lmax)
        i = 0
        for tb in tbs:
            n_k = len(tb.rbgs)
            s = sinr[i:i + n_k]                                                      # (n_k, spr, Lmax)
            mk = mine[i:i + n_k]
            vals = [s[a][:, mk[a]] for a in range(n_k)]                               # (spr, rank) each
            tb._sinr = np.concatenate([v.T.ravel() for v in vals])
            i += n_k

    @staticmethod
    def _log_l(log, tb, eff, ok, n):
        log["ue"].append(tb.u)
        log["cell"].append(tb.c)
        log["slot"].append(tb.first)
        log["mcs"].append(tb.mcs)
        log["tbs"].append(tb.tbs)
        log["n_prb"].append(tb.n_prb)
        log["sinr_db"].append(10 * math.log10(max(getattr(tb, "_eff1", eff), 1e-30)))
        log["n_tx"].append(tb.tx)
        log["ok"].append(ok)
        log["layers"].append(tb.rank)
        log["pred_db"].append(getattr(tb, "_pred", np.nan))
        log["bits"].append(tb.bits)
        log["done"].append(n)
