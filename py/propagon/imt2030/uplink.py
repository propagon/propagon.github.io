"""Uplink multi-user MIMO of a whole network with full buffers.

Report ITU-R M.2577-0 asks for uplink system-level simulation in seven of its
evaluations: the average and 5th percentile spectral efficiency, the uplink
user data rate, the SINR distribution of the mobility and connection density
evaluations, and optionally reliability and the composite requirement.
:class:`UplinkMIMO` simulates it for every cell of a Propagon System network:

* **Users** send up to ``max_rank`` layers with a wideband precoder (the
  dominant eigenvectors of the channel to the serving cell, as non-codebook
  PUSCH does from reciprocity) and equal power per layer. Open-loop power
  control of TS 38.213 clause 7.1.1 (``p0_dbm`` per 15 kHz PRB as there,
  ``alpha``) up to ``p_max_dbm``; the power is shared by the resource block
  groups (RBGs) a user may take.
* **Scheduler**: per slot, cell and RBG, users are added greedily while the
  proportional fair sum of the rates grows, up to ``max_layers`` layers and
  ``max_users`` users (``max_users=1`` is single-user MIMO). Power-limited
  users get at most as many RBGs as their power supports at the target level,
  but at least ``min_rbg``. The decision uses a running average of the measured
  interference covariance (weight ``csi_im_weight`` of the latest slot).
  ``scheduler="rr"`` instead gives every RBG to one user in turn, with the
  RBGs of a user moving through the band from slot to slot.
* **Receiver**: MMSE with interference rejection (MMSE-IRC) over all receive
  chains, against the users of all explicit cells. The interference covariance
  is estimated in every RBG from the resource elements of the demodulation
  reference signal, less those that the channel estimates use up
  (``covariance_re`` sets another number, ``inf`` a covariance known exactly):
  a sample covariance, shrunk towards white noise. With 64 chains that costs
  a third of the spectral efficiency against an exact one. The channel estimate
  has the least-squares error of a delay window as long as the cyclic prefix,
  which raises noise plus interference by the factor 1 + L / G for L
  co-scheduled layers and the estimation gain G (``estimation_gain_db``;
  None: from the reference signal resource elements).
* **Link adaptation**: one transport block per user and slot, MCS from the
  predicted SINR, the mean difference between the SINR that the receiver
  measured in earlier slots and what was predicted for them, and an outer
  loop; block errors from the link abstraction. A
  lost block counts zero bits (its retransmission takes the resources of a
  new block, no soft combining gain is assumed).

The fading is evaluated at ``snapshots`` instants ``snapshot_s`` apart with
``slots`` uplink slots each. Not modelled: closed-loop power control, Doppler
within a slot, precoder quantization, control channel errors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..system.abstraction import MIESMAbstraction
from ..system.fading import NetworkChannel

__all__ = ["UplinkMIMO", "UplinkResult"]

CP_FRACTION = 144.0 / 2048.0


@dataclass
class UplinkResult:
    """``user_bits`` per data resource element of the carrier (U,),
    ``cell_bits`` per data resource element (C,), ``sinr_rx_db``: the user's
    mean received power per receive chain, without fading and precoding, over
    the interference plus noise where it was scheduled, averaged in dB over
    the slots (the SINR of the link-level steps of Report ITU-R M.2577-0,
    which add fading and precoding themselves),
    ``sinr_post_db``: mean SINR per layer after the MMSE receiver, ``share``:
    mean share of the band a user occupies in a slot where it is scheduled,
    ``activity``: share of the slots with a grant, and run statistics."""

    user_bits: np.ndarray
    cell_bits: np.ndarray
    sinr_rx_db: np.ndarray
    sinr_post_db: np.ndarray
    share: np.ndarray
    activity: np.ndarray
    iot_db: float
    bler: float
    mean_layers: float
    mean_users: float
    dmrs_re_per_prb: int
    info: dict = field(default_factory=dict)


@dataclass
class UplinkMIMO:
    """See the module docstring. ``lb``: a link budget
    (:func:`~propagon.system.link_budget`); ``bs_antenna`` / ``ue_antenna``:
    arrays whose ports are the receive chains and the UE antennas; ``n_sites``:
    sites with explicit fading per user (the users of all other cells add
    white interference of their mean power, which no receiver can suppress:
    too few sites make the uplink look worse than it is); ``abstraction``: a
    :class:`~propagon.system.LinkAbstraction` (default: MCS table 2, 256QAM)."""

    lb: object
    bs_antenna: object = None
    ue_antenna: object = None
    n_prb: int = 51
    scs: float = 30e3
    prb_per_rbg: int = 4
    p_max_dbm: float = 23.0
    p0_dbm: float = -90.0
    alpha: float = 0.8
    max_layers: int = 12
    max_users: int | None = None
    scheduler: str = "pf"
    max_rank: int = 2
    min_rbg: int = 1
    n_sites: int = 3
    snapshots: int = 4
    slots: int = 10
    warmup: int = 10
    snapshot_s: float = 0.02
    target_bler: float = 0.1
    csi_im_weight: float = 0.3
    estimation_gain_db: float | None = None
    covariance_re: float | None = None
    abstraction: object = None
    release: int = 19
    seed: int = 0
    channel: object = None

    def _prepare(self):
        if self.scheduler not in ("pf", "rr"):
            raise ValueError("scheduler must be 'pf' or 'rr'")
        rng = self.rng = np.random.default_rng(self.seed)
        lb, net = self.lb, self.lb.network
        self.U, self.C = len(lb.ues), net.n_cells
        self.F = max(1, self.n_prb // self.prb_per_rbg)
        self.mu = int(round(math.log2(self.scs / 15e3)))
        ch = self.channel or NetworkChannel(lb, n_sites=self.n_sites, ue_antenna=self.ue_antenna,
                                            bs_antenna=self.bs_antenna, scs=self.scs, n_prb=self.n_prb,
                                            seed=int(rng.integers(1 << 31)), release=self.release)
        f = (np.arange(self.F) - (self.F - 1) / 2) * self.prb_per_rbg * 12 * self.scs
        ts = np.arange(self.snapshots) * self.snapshot_s
        serving = self.serving = np.asarray(lb.serving)
        self.members = [np.flatnonzero(serving == c) for c in range(self.C)]
        self.nmax = max(1, max(len(m) for m in self.members))
        g = 10 ** (lb.coupling_db / 10)
        self.pl_db = -lb.coupling_db[np.arange(self.U), serving]
        # effective channels (T, F, R, Nbs) of every explicit (user, cell) pair, after the user's precoder
        into = [[] for _ in range(self.C)]
        R = self.max_rank
        self.eig = np.zeros((self.snapshots, self.U, R))
        self.G = {}
        for u in range(self.U):
            H = ch.response(ts, users=[u], freqs=f)[0]                              # (T, L, F, Nue, Nbs)
            cells = [int(c) for c in ch.links[u]]
            s = cells.index(int(serving[u]))
            X = np.swapaxes(H[:, s].reshape(len(ts), -1, *H.shape[-2:]), -1, -2)     # (T, F, Nbs, Nue)
            cov = np.einsum("tfbi,tfbj->tij", X.conj(), X) / (self.F * H.shape[-1])
            lam, V = np.linalg.eigh(cov)
            r = min(R, V.shape[-1])
            V = V[..., ::-1][..., :r]
            self.eig[:, u, :r] = np.maximum(lam[..., ::-1][..., :r], 0.0)
            E = np.einsum("tlfib,tir->tlfrb", H, V).astype(np.complex64)
            if r < R:
                E = np.concatenate([E, np.zeros(E.shape[:3] + (R - r, E.shape[-1]), np.complex64)], 3)
            for l, c in enumerate(cells):
                self.G[(u, c)] = E[:, l]
                into[c].append(u)
        self.into = [np.array(x, int) for x in into]
        self.Nb = next(iter(self.G.values())).shape[-1]
        far = g.copy()
        for c in range(self.C):
            far[self.into[c], c] = 0.0
        self.g_far = far                                                           # not explicit: mean power per chain
        nf = np.array([c.noise_figure_db for c in net.cells])
        self.noise = 10 ** ((-174.0 + nf + 10 * math.log10(12 * self.scs)) / 10)     # mW per PRB
        # grants: RBGs a user may take, and its power per PRB
        target = self.p0_dbm + 10 * math.log10(2 ** self.mu) + self.alpha * self.pl_db
        fit = 10 ** ((self.p_max_dbm - target) / 10) / self.prb_per_rbg
        self.M = np.clip(np.floor(fit + 1e-9), min(self.min_rbg, self.F), self.F).astype(int)
        self.p_prb = 10 ** (np.minimum(target, self.p_max_dbm - 10 * np.log10(self.M * self.prb_per_rbg)) / 10)
        big = self.max_layers > 6
        self.dmrs = 24 if big else 12
        # Type 2 reference signals: every layer has the energy of dmrs REs per PRB; a CP-long
        # delay window has 12 x CP_FRACTION unknowns per PRB
        self.gain = (10 ** (self.estimation_gain_db / 10) if self.estimation_gain_db is not None
                     else self.dmrs / (12 * CP_FRACTION))
        self.ab = self.abstraction or MIESMAbstraction(table=2, n_symb=14, n_dmrs_prb=self.dmrs)
        nref = max(self.prb_per_rbg, self.n_prb // 4)
        self.lut_thr = np.maximum.accumulate(self.ab.thresholds_db(nref, self.target_bler))
        self.lut_se = np.array([m.qm * m.rate for m in self.ab.mcs])
        self.qm = np.array([m.qm for m in self.ab.mcs])

    def _se(self, x_db):
        i = np.searchsorted(self.lut_thr, x_db, side="right") - 1
        low = self.lut_se[0] * 10 ** (np.minimum(x_db - self.lut_thr[0], 0.0) / 10)
        return np.where(i >= 0, self.lut_se[np.maximum(i, 0)], np.where(x_db < self.lut_thr[0] - 6, 0.0, low))

    def _covariance(self, t, act):
        """Interference-plus-noise covariance (C, F, Nb, Nb) of the grants
        ``act`` (U, F) bool."""
        C, F, Nb = self.C, self.F, self.Nb
        R = np.zeros((C, F, Nb, Nb), np.complex64)
        amp = np.sqrt(self.p_prb / self.rank)
        for c in range(C):
            us = [u for u in self.into[c] if self.serving[u] != c and act[u].any()]
            if us:
                A = np.concatenate([self.G[(u, c)][t] * (amp[u] * act[u])[:, None, None].astype(np.float32)
                                    * self.on[u][None, :, None] for u in us], 1)               # (F, sum R, Nb)
                R[c] = np.swapaxes(A, -1, -2) @ A.conj()
        white = self.noise[:, None] + self.g_far.T @ (self.p_prb[:, None] * act * (self.serving[:, None] >= 0))
        own = np.zeros((C, F))
        for c, m in enumerate(self.members):                     # own users are never "far", but stay exact if they are
            own[c] = (self.g_far[m, c][:, None] * self.p_prb[m][:, None] * act[m]).sum(0)
        idx = np.arange(Nb)
        R[..., idx, idx] += (white - own)[..., None].astype(np.float32)
        return R

    def _own(self, t):
        """Channels (C, F, Nb, n R) of the users of every cell with their powers."""
        C, F, n, r, Nb = self.C, self.F, self.nmax, self.max_rank, self.Nb
        A = np.zeros((C, F, n * r, Nb), np.complex64)
        amp = np.sqrt(self.p_prb / self.rank)
        for c, m in enumerate(self.members):
            for i, u in enumerate(m):
                A[c, :, i * r:(i + 1) * r] = self.G[(u, c)][t] * amp[u].astype(np.float32) * self.on[u][None, :, None]
        return np.swapaxes(A, -1, -2)

    @staticmethod
    def _gram(X, R):
        """Whitened Gram matrices (C, F, n R, n R) of the channels ``X`` under the
        covariance ``R``."""
        Q = np.swapaxes(X.conj(), -1, -2) @ np.linalg.solve(R, X)
        return 0.5 * (Q + np.swapaxes(Q.conj(), -1, -2)).astype(np.complex128)

    def _estimate(self, R, samples):
        """What a receiver measures over ``samples`` resource elements when
        ``R`` (C, F, Nb, Nb) is the true covariance: (Y, d) with the estimate
        Y Y^H + d I. It is the sample covariance, shrunk towards a multiple of
        the identity with the weight that minimizes the expected squared error
        for complex Gaussian samples (the two unknown traces in it are
        estimated from the sample covariance)."""
        Nb, K = self.Nb, int(samples)
        Z = self.rng.standard_normal(R.shape[:-1] + (K, 2), dtype=np.float32)
        Y = np.linalg.cholesky(R) @ (Z[..., 0] + 1j * Z[..., 1]) * np.float32(1 / math.sqrt(2 * K))
        a = (np.abs(Y) ** 2).sum((-1, -2), dtype=float) ** 2                        # squared trace
        YH = np.swapaxes(Y.conj(), -1, -2)
        b = (np.abs(Y @ YH if K >= Nb else YH @ Y) ** 2).sum((-1, -2), dtype=float)           # trace of the square
        a0, b0 = np.maximum(a - b / K, 0.0) / (1 - K ** -2.0), np.maximum(b - a / K, a / Nb) / (1 - K ** -2.0)
        num = a0 - b0 / Nb
        w = np.clip(num / np.maximum(num + K * (b0 - a0 / Nb), 1e-30), 1e-6, 1.0)
        return Y * np.sqrt(1.0 - w)[..., None, None].astype(np.float32), (w * np.sqrt(a) / Nb).astype(np.float32)

    @staticmethod
    def _whiten(Y, d, X):
        """(Y Y^H + d I)^-1 X, by the smaller of the two possible systems"""
        YH = np.swapaxes(Y.conj(), -1, -2)
        wide = Y.shape[-1] >= Y.shape[-2]
        G = Y @ YH if wide else YH @ Y
        idx = np.arange(G.shape[-1])
        G[..., idx, idx] += d[..., None]
        if wide:
            return np.linalg.solve(G, X)
        return (X - Y @ np.linalg.solve(G, YH @ X)) / d[..., None, None]

    def _greedy(self, Q, allowed, w, olla, layers_guess):
        """Greedy proportional fair pairing of every cell and RBG at once:
        (C, F, n) bool and the predicted layer SINRs (linear)."""
        C, F, n, r = self.C, self.F, self.nmax, self.max_rank
        P, D = C * F, n * r
        M = Q.reshape(P, D, D) / (1.0 + layers_guess / self.gain)
        M = M + np.eye(D)
        Mkk = M.reshape(P, n, r, n, r)[:, np.arange(n), :, np.arange(n)].swapaxes(0, 1)      # (P, n, r, r)
        on = np.repeat(self.on_c[:, None], F, 1).reshape(P, n, r)                   # active layers
        al = allowed.reshape(P, n)
        ww = np.repeat(w[:, None], F, 1).reshape(P, n)
        oo = np.repeat(olla[:, None], F, 1).reshape(P, n)
        nl = on.sum(2)
        sel = np.zeros((P, n), bool)
        # every problem still open after step j has j users: their layers idx (p, j r) and inverse Inv
        p = np.arange(P)
        idx = np.zeros((P, 0), int)
        Inv = np.zeros((P, 0, 0), complex)
        cur, used = np.zeros(P), np.zeros(P, int)
        for j in range(min(n, self.max_users or n)):
            q = np.arange(len(p))
            S = Mkk[p]
            if j:
                Msk = M[p[:, None], idx]                                            # (p, s, D)
                X = Inv @ Msk
                Xk = X.reshape(len(p), j * r, n, r)
                S = S - np.einsum("psna,psnb->pnab", Msk.reshape(len(p), j * r, n, r).conj(), Xk, optimize=True)
            Si = np.linalg.inv(S + 1e-12 * np.eye(r))
            new = np.real(np.einsum("pkaa->pka", Si))
            sin_new = np.maximum(1.0 / np.maximum(new, 1e-12) - 1.0, 1e-9)
            met = (self._se(10 * np.log10(sin_new) + oo[p][:, :, None]) * on[p]).sum(2) * ww[p]
            if j:
                Y = np.einsum("psna,pnab->psnb", Xk, Si, optimize=True)
                dg = np.real(np.einsum("pss->ps", Inv))[:, :, None] + np.real((Y * Xk.conj()).sum(3))
                sin_old = np.maximum(1.0 / np.maximum(dg, 1e-12) - 1.0, 1e-9)
                user = idx // r
                se_old = self._se(10 * np.log10(sin_old) + oo[p[:, None], user][:, :, None])
                met = met + (se_old * (ww[p[:, None], user] * on[p[:, None], user, idx % r])[:, :, None]).sum(1)
            ok = al[p] & ~sel[p] & (used[:, None] + nl[p] <= self.max_layers)
            met = np.where(ok, met, -1.0)
            k = met.argmax(1)
            i = np.flatnonzero(met[q, k] > cur * 1.001 + 1e-12)
            if not i.size:
                break
            pi, ki = p[i], k[i]
            sel[pi, ki] = True
            cur, used = met[i, ki], used[i] + nl[pi, ki]
            Ss = Si[i, ki]
            if j:
                Xs = Xk[i, :, ki]                                                   # (i, s, r)
                B = -Xs @ Ss
                Inv = np.block([[Inv[i] - B @ np.swapaxes(Xs.conj(), -1, -2), B], [np.swapaxes(B.conj(), -1, -2), Ss]])
            else:
                Inv = Ss
            idx = np.concatenate([idx[i], ki[:, None] * r + np.arange(r)], 1)
            p = pi
        return sel.reshape(C, F, n)

    def _round_robin(self, s):
        """Grants (C, F, n) bool of slot ``s``: one user per RBG in turn, at most
        as many RBGs as the power of a user supports."""
        F = self.F
        sel = np.zeros((self.C, F, self.nmax), bool)
        for c, m in enumerate(self.members):
            if len(m):
                i = (np.arange(F) + s * (F + 1)) % len(m)
                nth = np.arange(F) // len(m)                                        # a user's first, second, ... RBG
                sel[c, np.arange(F), i] = nth < self.M[m][i]
        return sel

    def _sinr(self, Q, sel, layers, P0=None):
        """Layer SINRs (C, F, n, r) of the grants ``sel`` with ``layers`` (C, F)
        co-scheduled layers after the MMSE receiver. ``Q``: Gram matrices of
        :meth:`_gram` for the covariance the receiver uses; ``P0``: the noise
        and interference behind its whitening filter, H^H Q^-1 R Q^-1 H, when
        that covariance is not the true R."""
        C, F, n, r = self.C, self.F, self.nmax, self.max_rank
        P, D = C * F, n * r
        act = (sel[..., None] & self.on_c[:, None]).reshape(P, D)
        s = max(1, int(act.sum(1).max()))
        idx = np.argsort(~act, axis=1, kind="stable")[:, :s]                        # the granted layers first
        m = np.take_along_axis(act, idx, 1)
        pick = (np.arange(P)[:, None, None], idx[:, :, None], idx[:, None, :])
        scale = m[:, :, None] * m[:, None, :] / (1.0 + layers.reshape(P) / self.gain)[:, None, None]
        B = Q.reshape(P, D, D)[pick] * scale
        inv = np.linalg.inv(B + np.eye(s))
        if P0 is None:
            x = 1.0 / np.maximum(np.real(np.einsum("pii->pi", inv)), 1e-12) - 1.0
        else:
            T = inv @ B
            own = np.abs(np.einsum("pii->pi", T)) ** 2
            rest = (np.abs(T) ** 2).sum(2) - own + np.real(np.einsum("pij,pjk,pki->pi", inv, P0.reshape(P, D, D)[pick] * scale, inv,
                                                                     optimize=True))
            x = own / np.maximum(rest, 1e-30)
        out = np.zeros((P, D))
        np.put_along_axis(out, idx, np.maximum(x, 0.0) * m, 1)
        return out.reshape(C, F, n, r)

    def _receive(self, X, R, sel, layers):
        """Layer SINRs of the grants with the covariance ``R`` known exactly or
        estimated (``covariance_re``)."""
        K = self.covariance_re
        if K is None:
            # what the channel estimates leave of the reference signal of one RBG
            K = self.prb_per_rbg * (self.dmrs - 12 * CP_FRACTION * float(np.mean(layers[layers > 0]) if (layers > 0).any() else 0))
        if not math.isfinite(K):
            return self._sinr(self._gram(X, R), sel, layers)
        A = self._whiten(*self._estimate(R, max(int(K), 2)), X)
        XH = np.swapaxes(X.conj(), -1, -2)
        Q = (XH @ A).astype(np.complex128)
        P0 = (np.swapaxes(A.conj(), -1, -2) @ (R @ A)).astype(np.complex128)
        return self._sinr(0.5 * (Q + np.swapaxes(Q.conj(), -1, -2)), sel, layers, P0)

    def run(self) -> UplinkResult:
        """Simulate ``warmup`` + ``snapshots x slots`` uplink slots."""
        self._prepare()
        U, C, F, n, r, rng = self.U, self.C, self.F, self.nmax, self.max_rank, self.rng
        avg = np.full(U, 1e-3)
        olla, gap, heard = np.zeros(U), np.zeros(U), np.zeros(U)
        bits, sched, share = np.zeros(U), np.zeros(U), np.zeros(U)
        rxi, rxn, post, postn = np.zeros(U), np.zeros(U), np.zeros(U), np.zeros(U)
        sent = lost = 0
        iot, lay, usr, cnt, counted = 0.0, 0.0, 0.0, 0, 0
        slot_of = np.zeros(U, int)
        for m in self.members:
            slot_of[m] = np.arange(len(m))
        valid = np.zeros((C, n), bool)
        for c, m in enumerate(self.members):
            valid[c, :len(m)] = True
        w_c = np.zeros((C, n))
        o_c = np.zeros((C, n))
        re_prb = 12 * 14 - self.dmrs
        layers_guess = 1.0 if self.max_users == 1 else 0.6 * min(self.max_layers, n * r)
        R = None
        total = self.warmup + self.snapshots * self.slots
        for s in range(total):
            t = 0 if s < self.warmup else (s - self.warmup) // self.slots
            if s == 0 or (s >= self.warmup and (s - self.warmup) % self.slots == 0):
                # rank: best single-user rate over the noise and a typical 5 dB interference rise
                e = self.eig[t] * self.Nb * (self.p_prb / (self.noise[self.serving] * 3.2))[:, None]
                rate = np.stack([self._se(10 * np.log10(np.maximum(e[:, :q] / q, 1e-9))).sum(1) for q in range(1, r + 1)], 1)
                self.rank = 1 + np.argmax(rate > rate.max(1, keepdims=True) * 0.999, axis=1)
                self.on = (np.arange(r)[None] < self.rank[:, None])
                self.on_c = np.zeros((C, n, r), bool)
                for c, m in enumerate(self.members):
                    self.on_c[c, :len(m)] = self.on[m]
                self.on = self.on.astype(np.float32)
                if R is None:
                    # start: a random third of the users of every cell
                    R = self._covariance(t, np.repeat((rng.random(U) < 0.34)[:, None], F, 1))
            X = self._own(t)
            Q0 = self._gram(X, R)
            for c, m in enumerate(self.members):
                w_c[c, :len(m)] = 1.0 / avg[m]
                o_c[c, :len(m)] = olla[m] + gap[m]
            # RBGs of power-limited users: their best ones
            q = np.real(np.einsum("cfii->cfi", Q0)).reshape(C, F, n, r).sum(3)
            M = np.zeros((C, n), int)
            for c, m in enumerate(self.members):
                M[c, :len(m)] = self.M[m]
            if self.max_users == 1:
                order = np.argsort(np.argsort(-(self._se(10 * np.log10(q + 1e-9)) * w_c[:, None] + 1e-9 * q), axis=1), axis=1)
            else:
                order = np.argsort(np.argsort(-q, axis=1), axis=1)
            allowed = (order < M[:, None]) & valid[:, None]
            sel = self._greedy(Q0, allowed, w_c, o_c, layers_guess) if self.scheduler == "pf" else self._round_robin(s)
            L = (sel * self.on_c.sum(2)[:, None]).sum(2)
            layers_guess = 0.9 * layers_guess + 0.1 * float(L.mean())
            pred = self._sinr(Q0, sel, L)
            act = np.zeros((U, F), bool)
            for c, m in enumerate(self.members):
                act[m] = sel[c, :, :len(m)].T
            Rn = self._covariance(t, act)
            ni = np.real(np.einsum("cfii->cf", Rn)) / self.Nb
            R = Rn if s == 0 else (1 - self.csi_im_weight) * R + self.csi_im_weight * Rn
            real = self._receive(X, Rn, sel, L)
            got = np.zeros(U)
            count = s >= self.warmup
            for u in np.flatnonzero(act.any(1)):
                c, i, k = self.serving[u], slot_of[u], self.rank[u]
                fs = act[u]
                nprb = int(fs.sum()) * self.prb_per_rbg
                x = pred[c, fs, i, :k].ravel()
                mcs, tb, _ = self.ab.select_mcs(x, nprb, self.target_bler, olla[u] + gap[u], layers=int(k))
                y = real[c, fs, i, :k].ravel()
                eff = self.ab.effective_sinr(y, int(self.qm[mcs]))
                miss = 10 * math.log10(max(eff, 1e-6) / max(self.ab.effective_sinr(x, int(self.qm[mcs])), 1e-6))
                heard[u] += 1
                gap[u] += (miss - gap[u]) / min(heard[u], 20)
                pe = float(self.ab.bler(eff, mcs, tb, self.ab.n_re(nprb) * int(k)))
                ok = rng.random() >= pe
                olla[u] = np.clip(olla[u] + (0.1 * self.target_bler / (1 - self.target_bler) if ok else -0.1) * 5, -10, 6)
                got[u] = tb * ok
                if count:
                    sent += 1
                    lost += not ok
                    sched[u] += 1
                    share[u] += fs.mean()
                    rxi[u] += 10 * math.log10(float(np.mean(ni[c, fs])))
                    rxn[u] += 1
                    post[u] += float(np.mean(10 * np.log10(np.maximum(y, 1e-6))))
                    postn[u] += 1
            avg = 0.9 * avg + 0.1 * got / (re_prb * F * self.prb_per_rbg)
            avg = np.maximum(avg, 1e-6)
            if count:
                bits += got
                counted += 1
                iot += float(np.mean(ni / self.noise[:, None]))
                lay += float(L.mean())
                usr += float(sel.sum(2).mean())
        per_re = counted * re_prb * F * self.prb_per_rbg
        ub = bits / per_re
        cb = np.bincount(self.serving, weights=ub, minlength=C)
        rx = np.where(rxn > 0, 10 * np.log10(self.p_prb) - self.pl_db - rxi / np.maximum(rxn, 1), -90.0)
        return UplinkResult(ub, cb, rx, post / np.maximum(postn, 1),
                            share / np.maximum(sched, 1), sched / counted, 10 * math.log10(iot / counted),
                            lost / max(sent, 1), lay / counted, usr / counted, self.dmrs,
                            dict(rank=self.rank.tolist(), rbg=self.F, estimation_gain_db=10 * math.log10(self.gain),
                                 receive_chains=self.Nb, slots=counted))
