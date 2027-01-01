"""Slot-level system simulation (Propagon System module 3).

:class:`SystemSimulation` runs a network slot by slot in the downlink or the
uplink: traffic arrives in per-user buffers; every cell schedules its users
on resource block groups from delayed CSI; the link abstraction picks the
MCS (with outer-loop link adaptation) and decides whether each transport
block is received; failed blocks are retransmitted with chase combining.

Physical layer per slot: the fast-fading MIMO channel of every user to its
``n_links`` strongest cells (serving cell first) at ``samples_per_rbg``
frequencies per RBG, from :class:`NetworkChannel`; all other cells add their
large-scale power when they transmit on that RBG. Downlink: eigen-beamforming
on the dominant right singular vector from the CSI (no codebook
quantization), one layer, equal power per PRB, interference from the
precoders that the other cells actually use, MMSE-IRC receiver. Uplink: one
UE antenna, open-loop power control of TS 38.213 V19.5.0 Clause 7.1.1
(P0, alpha, maximum power; no closed loop and no Delta_TF), MMSE-IRC over
the BS ports.
"""
from __future__ import annotations

import math
import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..antenna import AntennaArray
from .abstraction import LinkAbstraction, MIESMAbstraction, rbg_size
from .budget import LinkBudget, thermal_noise_dbm
from .fading import NetworkChannel
from .network import require_one_carrier
from .scheduler import OuterLoop, make_scheduler
from .traffic import FullBuffer, FTPModel1, Packets

__all__ = ["SystemSimulation", "SimulationResult"]


class _ChannelPack:
    """Channels of every user to a fixed set of ``links`` (U, L) cells at
    the frequencies ``freqs`` (S,), evaluated for one time at a time. Rays of
    one delay group are summed with their Doppler phases, then each group's
    delay phasor (precomputed) is applied."""

    def __init__(self, ch: NetworkChannel, links: np.ndarray, freqs: np.ndarray, dtype=np.complex64):
        U, L = links.shape
        self.U, self.L, self.S = U, L, len(freqs)
        Cs, nus, starts, taus_all, owner = [], [], [], [], []
        off = 0
        for u in range(U):
            coefs = ch.user_coefficients(u)
            pos = {int(c): i for i, c in enumerate(ch.links[u])}
            for l, c in enumerate(links[u]):
                C, tau, nu = coefs[pos[int(c)]]
                o = np.argsort(tau, kind="stable")
                C, tau, nu = C[o], tau[o], nu[o]
                st = np.r_[0, np.flatnonzero(np.diff(tau)) + 1]
                Cs.append(C.reshape(len(tau), -1).astype(dtype))
                nus.append(nu)
                starts.append(st + off)
                taus_all.append(tau[st])
                owner.append(np.full(len(st), u * L + l))
                off += len(tau)
            self.Nr, self.Nt = C.shape[1], C.shape[2]
        nu = np.concatenate(nus)
        starts = np.concatenate(starts)
        n_g = np.array([len(t) for t in taus_all])
        self.G = int(n_g.max())
        # padded position of every group
        slot_in_link = np.concatenate([np.arange(k) for k in n_g])
        gpos = np.concatenate(owner) * self.G + slot_in_link
        # groups sorted by their number of rays (each group's rays stay in order, so the sums of
        # at() are unchanged): the rays of all groups of one size form one (groups, rays, Nr Nt) block
        size = np.diff(np.r_[starts, off])
        go = np.argsort(size, kind="stable")
        ridx = np.concatenate([np.arange(starts[g], starts[g] + size[g]) for g in go])
        # the coefficients move to their new places link by link: with 128 ports they fill gigabytes, and a
        # second copy of all of them would double what the simulation needs
        place = np.empty(off, int)
        place[ridx] = np.arange(off)
        self.C = np.empty((off, self.Nr * self.Nt), dtype)
        Cs.reverse()
        r0 = 0
        while Cs:
            x = Cs.pop()
            self.C[place[r0:r0 + len(x)]] = x
            r0 += len(x)
        self.nu = nu[ridx]
        sz = size[go]
        self.starts = np.r_[0, np.cumsum(sz)[:-1]]
        self.gpos = gpos[go]
        link_of_ray = np.repeat(np.concatenate(owner), size)[ridx]
        self.link_rays = np.argsort(link_of_ray, kind="stable")
        self.link_ptr = np.searchsorted(link_of_ray[self.link_rays], np.arange(U * L + 1))
        self._blocks = []
        g0 = 0
        for n in np.unique(sz):
            ng = int(np.sum(sz == n))
            r0 = int(self.starts[g0])
            self._blocks.append((g0, ng, int(n), r0))
            g0 += ng
        E = np.zeros((U * L, self.S, self.G), dtype)
        for i, t in enumerate(taus_all):
            E[i, :, :len(t)] = np.exp(-1j * 2 * np.pi * np.outer(freqs, t))
        self.E = E
        self.dtype = dtype

    def covariance(self, u: int, l: int = 0) -> np.ndarray:
        """(Nt, Nt) spatial covariance at the BS of link (u, l), per UE
        antenna: the ray powers through the port responses (the mean of
        h h^H over the random ray phases)."""
        i = u * self.L + l
        r = self.link_rays[self.link_ptr[i]:self.link_ptr[i + 1]]
        C = self.C[r].reshape(len(r), self.Nr, self.Nt).astype(np.complex128)
        return np.einsum("rnt,rnq->tq", C, np.conj(C)) / self.Nr

    def at(self, t: float) -> np.ndarray:
        """(U, L, S, Nr, Nt) channel at time ``t`` (s)."""
        w = np.exp(1j * (2 * np.pi * t) * self.nu).astype(self.dtype)
        g = np.add.reduceat(self.C * w[:, None], self.starts, axis=0)
        gp = np.zeros((self.U * self.L * self.G, self.C.shape[1]), self.dtype)
        gp[self.gpos] = g
        H = np.matmul(self.E, gp.reshape(self.U * self.L, self.G, -1))
        return H.reshape(self.U, self.L, self.S, self.Nr, self.Nt)

    def at_fast(self, t: float) -> np.ndarray:
        """:meth:`at` with the Doppler sums of each block of equal-size delay
        groups as one batched matrix product (faster for large arrays; the
        same channel up to rounding)."""
        K = self.C.shape[1]
        gp = np.zeros((self.U * self.L * self.G, K), self.dtype)
        a = (2 * np.pi * t)
        for g0, ng, n, r0 in self._blocks:
            w = np.exp(1j * a * self.nu[r0:r0 + ng * n]).astype(self.dtype).reshape(ng, 1, n)
            Cb = self.C[r0:r0 + ng * n].reshape(ng, n, K)
            gp[self.gpos[g0:g0 + ng]] = (w @ Cb)[:, 0]
        H = np.matmul(self.E, gp.reshape(self.U * self.L, self.G, -1))
        return H.reshape(self.U, self.L, self.S, self.Nr, self.Nt)


def _dominant_right(H):
    """Unit dominant right singular vectors of H (..., Nr, Nt) -> (..., Nt)
    (computed in double precision on H scaled to unit norm)."""
    Nr, Nt = H.shape[-2:]
    out_dtype = H.dtype
    if Nt == 1:
        return np.ones(H.shape[:-2] + (1,), out_dtype)
    H = H.astype(np.complex128)
    H = H / np.maximum(np.linalg.norm(H, axis=(-2, -1), keepdims=True), 1e-300)
    if Nr == 1:
        v = np.conj(H[..., 0, :])
    elif Nr == 2:
        M = H @ np.conj(np.swapaxes(H, -1, -2))                     # (.., 2, 2)
        p, r, q = M[..., 0, 0].real, M[..., 1, 1].real, M[..., 0, 1]
        lam = 0.5 * (p + r) + np.sqrt(0.25 * (p - r) ** 2 + np.abs(q) ** 2)
        u = np.stack([q, lam - p], -1)
        small = np.abs(q) < 1e-12 * np.maximum(p + r, 1e-300)
        u[small] = np.where((p >= r)[small][:, None], np.array([1, 0], H.dtype), np.array([0, 1], H.dtype))
        v = np.einsum("...rt,...r->...t", np.conj(H), u)
    else:
        Hh = np.conj(np.swapaxes(H, -1, -2))
        v = np.conj(H[..., 0, :])[..., None]
        for _ in range(6):                                          # H^H (H v): far less work than (H^H H) v with many ports
            v = Hh @ (H @ v)
            v /= np.maximum(np.linalg.norm(v, axis=-2, keepdims=True), 1e-300)
        v = v[..., 0]
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)
    return v.astype(out_dtype)


def _quad_inv(R, g):
    """g^H R^-1 g for Hermitian R (..., N, N) and g (..., N) (real; double
    precision)."""
    R = R.astype(np.complex128)
    g = g.astype(np.complex128)
    N = R.shape[-1]
    if N == 1:
        return (np.abs(g[..., 0]) ** 2 / R[..., 0, 0].real)
    if N == 2:
        a, d, b = R[..., 0, 0].real, R[..., 1, 1].real, R[..., 0, 1]
        det = np.maximum(a * d - np.abs(b) ** 2, 1e-300)
        g0, g1 = g[..., 0], g[..., 1]
        return (d * np.abs(g0) ** 2 + a * np.abs(g1) ** 2 - 2 * np.real(b * np.conj(g0) * g1)) / det
    x = np.linalg.solve(R, g[..., None])[..., 0]
    return np.real(np.sum(np.conj(g) * x, -1))


@dataclass(eq=False)
class _TB:
    u: int
    c: int
    mcs: int
    tbs: int
    n_prb: int
    rbgs: np.ndarray
    segs: list | None
    bits: float
    first: int
    tx: int = 0
    acc: np.ndarray | None = None
    due: int = 0
    w: np.ndarray | None = None


class _Buffers:
    """Transmit buffers of a packet traffic model: per-user queues of packets
    (arrival order), the bits of every packet sent, acknowledged, delivered
    (completion time) or dropped. ``unsent`` (U,) holds the bits waiting per
    user (not in flight); the methods keep it up to date."""

    def __init__(self, pk, U: int):
        self.pk = pk
        self.P = len(pk)
        self.ue, self.t, self.bits = pk.ue.astype(int), pk.t, pk.bits.astype(float)
        self.pdb = pk.pdb
        self.sent = np.zeros(self.P)
        self.ack = np.zeros(self.P)
        self.done = np.full(self.P, np.nan)
        self.drop = np.zeros(self.P, bool)
        self.drop_t = np.full(self.P, np.nan)
        self.queues = [deque() for _ in range(U)]
        self.ptr = 0
        self.unsent = np.zeros(U)

    def arrive(self, t: float, drop_expired: bool):
        """Packets that arrived by ``t`` join their queues; with
        ``drop_expired`` packets past their delay budget are dropped."""
        P, ue, pt, bits = self.P, self.ue, self.t, self.bits
        while self.ptr < P and pt[self.ptr] <= t:
            i = self.ptr
            self.queues[ue[i]].append(i)
            self.unsent[ue[i]] += bits[i]
            self.ptr += 1
        if drop_expired:
            for u in np.flatnonzero(self.unsent > 0):
                q = self.queues[u]
                while q and t - pt[q[0]] > self.pdb[q[0]]:
                    i = q.popleft()
                    self.drop[i] = True
                    self.drop_t[i] = t
                    self.unsent[u] -= bits[i] - self.sent[i]

    def fill(self, u: int, tbs: int, need: np.ndarray):
        """Fill a transport block of ``tbs`` bits for user ``u``: (contents,
        bits of user data in it); ``need`` is updated."""
        return self.take(u, float(min(tbs, need[u])), need)

    def take(self, u: int, bits: float, need: np.ndarray):
        """Fill a transport block of up to ``bits`` bits from user ``u``'s
        queue: returns (segments [(packet, bits)], bits taken); ``need`` is
        updated."""
        segs, left = [], bits
        for pid in self.queues[u]:
            if left <= 0:
                break
            avail = self.bits[pid] - self.sent[pid]
            if avail <= 0:
                continue
            take = min(avail, left)
            self.sent[pid] += take
            segs.append((pid, take))
            left -= take
        self.unsent[u] -= bits - left
        bits -= left
        need[u] -= bits
        return segs, bits

    def acked(self, u: int, segs, t_done: float):
        for pid, b in segs:
            if self.drop[pid]:
                continue
            self.ack[pid] += b
            if self.ack[pid] >= self.bits[pid] - 1e-6 and np.isnan(self.done[pid]):
                self.done[pid] = t_done
                q = self.queues[u]
                if pid in q:
                    q.remove(pid)

    def failed(self, u: int, segs):
        """A transport block lost after its last transmission: its bits wait
        again (unless their packet was dropped meanwhile)."""
        for pid, b in segs:
            if not self.drop[pid]:
                self.sent[pid] -= b
                self.unsent[u] += b

    def result(self) -> dict:
        return dict(ue=self.ue, t=self.t, bits=self.bits, pdb=self.pdb, flow=self.pk.flow, names=self.pk.names,
                    done=self.done, dropped=self.drop, drop_t=self.drop_t, acked_bits=self.ack)


@dataclass
class SimulationResult:
    """What a :class:`SystemSimulation` run produced.

    Per user: ``delivered_bits``, ``served_slots``, ``first_tx`` and
    ``first_nack`` (initial transmissions and their failures), ``olla_db``
    (final outer-loop offset), ``serving``. Per transport block (first
    transmission): ``tb`` dict of arrays (``ue``, ``cell``, ``slot``,
    ``mcs``, ``tbs``, ``n_prb``, ``sinr_db`` = effective SINR of the first
    transmission, ``n_tx`` = transmissions used, ``ok``). Per packet:
    ``packets`` dict of arrays (``ue``, ``t``, ``bits``, ``pdb``, ``flow``,
    ``done`` = completion time or NaN, ``dropped``, ``drop_t`` = time of
    the drop, ``acked_bits`` = bits delivered, also of packets not
    completed). Per cell: ``rbg_use`` and ``prb_use``
    (fraction of RBGs, and of PRBs, used over the run; a cell that serves no user stays
    idle, which happens with few users per cell because users attach to the
    strongest cell, not the one they were dropped in). ``slot_bits``:
    bits delivered in the network per slot. ``grid``: for the cells in
    ``record_cells``, the user of every RBG in every slot (n_slots, n_rbg),
    -1 = idle. ``slot_s``, ``n_slots``, ``config``."""
    direction: str
    n_slots: int
    slot_s: float
    serving: np.ndarray
    delivered_bits: np.ndarray
    served_slots: np.ndarray
    first_tx: np.ndarray
    first_nack: np.ndarray
    olla_db: np.ndarray
    tb: dict
    packets: dict | None
    rbg_use: np.ndarray
    slot_bits: np.ndarray
    config: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)
    prb_use: np.ndarray | None = None

    @property
    def duration(self) -> float:
        return self.n_slots * self.slot_s

    def throughput_bps(self) -> np.ndarray:
        """(U,) delivered bits per second over the run."""
        return self.delivered_bits / self.duration

    def initial_bler(self) -> float:
        return float(self.first_nack.sum() / max(self.first_tx.sum(), 1))

    def summary(self) -> dict:
        tp = self.throughput_bps() / 1e6
        n_cells = len(self.rbg_use)
        out = dict(direction=self.direction, users=int(len(tp)), slots=self.n_slots,
                   cell_throughput_mbps=round(float(tp.sum() / n_cells), 3),
                   user_throughput_mbps=dict(mean=round(float(tp.mean()), 3),
                                             p5=round(float(np.percentile(tp, 5)), 3),
                                             p50=round(float(np.percentile(tp, 50)), 3),
                                             p95=round(float(np.percentile(tp, 95)), 3)),
                   initial_bler=round(self.initial_bler(), 4),
                   rbg_use=round(float(self.rbg_use.mean()), 4),
                   cells_without_users=int(n_cells - np.unique(self.serving).size),
                   mean_mcs=round(float(np.mean(self.tb["mcs"])) if len(self.tb["mcs"]) else 0.0, 2))
        if self.packets is not None and len(self.packets["t"]):
            done = np.isfinite(self.packets["done"])
            out["packets"] = dict(total=int(len(done)), delivered=int(done.sum()),
                                  dropped=int(self.packets["dropped"].sum()))
        return out


@dataclass
class SystemSimulation:
    """Slot-level simulation of one link direction.

    ``lb``: link budget of the network and its users (serving cells,
    large-scale powers); ``traffic``: a traffic model, a :class:`Packets`
    list or None (full buffer); ``scheduler``: ``"pf"``, ``"rr"``,
    ``"max-rate"`` or a :class:`Scheduler`; ``abstraction``: a
    :class:`LinkAbstraction` (default :class:`MIESMAbstraction`);
    ``direction``: ``"DL"`` or ``"UL"``; ``n_slots``; ``scs`` (default 30 kHz
    below 10 GHz, else 120 kHz); ``n_prb`` (default 90 % of the bandwidth);
    ``rbg_config`` (TS 38.214 Table 5.1.2.2.1-1); ``samples_per_rbg``;
    ``n_sites`` / ``n_links``: sites and cells with explicit fast fading per
    user; ``ue_antenna`` (default two cross-polarized isotropic elements);
    ``csi_delay`` (slots, at least 1); ``csi_interference``: ``"measured"`` (the
    interference of the slot the CSI was measured in) or ``"full"`` (every
    cell transmitting); ``target_bler``, ``olla_step_db``; ``harq_max_tx``,
    ``harq_rtt`` (slots); ``drop_expired``: drop packets past their delay
    budget; uplink power control ``p0_dbm``, ``alpha``, ``p_max_dbm``;
    ``ul_interference_window``: slots over which the uplink CSI averages the
    measured interference; ``ul_phr``: limit each uplink allocation to the
    PRBs the UE can fill at its open-loop power per PRB (power headroom);
    ``attach``: ``"channel"`` (serving cell by the port-0 RSRP of the
    fast-fading channels, as in the TR 38.901 Table 7.8-2 calibration; the
    uplink path loss for power control comes from the same RSRP) or
    ``"budget"`` (keep the link budget's serving cells); ``record_cells``:
    cells whose resource grid (user per RBG and slot) is kept in the
    result."""
    lb: LinkBudget
    traffic: object = None
    scheduler: object = "pf"
    abstraction: LinkAbstraction | None = None
    direction: str = "DL"
    n_slots: int = 200
    scs: float | None = None
    n_prb: int | None = None
    rbg_config: int = 1
    samples_per_rbg: int = 2
    n_sites: int = 3
    n_links: int = 4
    ue_antenna: object = None
    ue_orientation: np.ndarray | None = None
    csi_delay: int = 4
    csi_interference: str = "measured"
    target_bler: float = 0.1
    olla_step_db: float = 0.5
    harq_max_tx: int = 4
    harq_rtt: int = 8
    drop_expired: bool = True
    p0_dbm: float = -90.0
    alpha: float = 0.8
    p_max_dbm: float = 23.0
    ul_interference_window: float = 20.0
    ul_phr: bool = True
    attach: str = "channel"
    record_cells: tuple = ()
    seed: int | None = 0
    channel: NetworkChannel | None = None

    # ------------------------------------------------------------------ #
    def _setup(self):
        lb, net = self.lb, self.lb.network
        self.rng = np.random.default_rng(self.seed)
        U, C = len(lb.ues), net.n_cells
        require_one_carrier(net, "SystemSimulation")
        if int(self.csi_delay) < 1:
            warnings.warn("csi_delay=0 is not modelled: the newest channel report is one slot old", stacklevel=3)
        fc = float(net.cells[0].fc)
        self.scs_ = float(self.scs or (30e3 if fc < 10e9 else 120e3))
        self.mu = int(round(math.log2(self.scs_ / 15e3)))
        self.slot_s = 1e-3 / 2 ** self.mu
        bw = float(net.cells[0].bandwidth)
        self.nprb = int(self.n_prb or max(1, int(bw * 0.9 // (12 * self.scs_))))
        P = rbg_size(self.nprb, self.rbg_config)
        self.K = int(math.ceil(self.nprb / P))
        self.rbg_prb = np.full(self.K, P)
        self.rbg_prb[-1] = self.nprb - P * (self.K - 1)
        spr = int(self.samples_per_rbg)
        self.spr = spr
        x = np.concatenate([k * P + (np.arange(spr) + 0.5) * self.rbg_prb[k] / spr - 0.5 for k in range(self.K)])
        self.freqs = (x - (self.nprb - 1) / 2) * 12 * self.scs_
        self.rbg_of = np.repeat(np.arange(self.K), spr)
        self.ab = self.abstraction or MIESMAbstraction()
        self.sched = make_scheduler(self.scheduler)
        self.olla = OuterLoop(self.target_bler, self.olla_step_db)
        # channels
        ue_ant = self.ue_antenna or AntennaArray(1, 1, "X", "omni", fc=fc)
        ch = self.channel
        if ch is None:
            ch = NetworkChannel(lb, n_sites=self.n_sites, ue_antenna=ue_ant, ue_orientation=self.ue_orientation,
                                scs=self.scs_, n_prb=self.nprb, seed=int(self.rng.integers(1 << 31)))
        self.ch = ch
        L = int(min(self.n_links, min(len(x) for x in ch.links)))
        self.serving, strength, self.pl_db = self._attach(ch, lb)
        links = np.zeros((U, L), int)
        for u in range(U):
            cand = np.array([c for c in ch.links[u] if c != self.serving[u]], int)
            cand = cand[np.argsort(-strength[u, cand])][:L - 1]
            links[u] = np.r_[self.serving[u], cand]
        self.links = links
        self.L = L
        self.linkpos = np.full((U, C), -1)
        for l in range(L):
            self.linkpos[np.arange(U), links[:, l]] = l
        self.pack = _ChannelPack(ch, links, self.freqs)
        self.Nr, self.Nt = self.pack.Nr, self.pack.Nt
        # powers (mW per PRB)
        self.p_cell = np.array([10 ** (c.power_dbm / 10) for c in net.cells]) / self.nprb
        self.n_ue = 10 ** (thermal_noise_dbm(12 * self.scs_, lb.ues.noise_figure_db) / 10) * np.ones(U)
        self.n_bs = np.array([10 ** (thermal_noise_dbm(12 * self.scs_, c.noise_figure_db) / 10) for c in net.cells])
        rx = 10 ** (lb.rx_dbm / 10) / self.nprb
        rx[np.arange(U)[:, None], links] = 0.0
        self.rx_res = rx                                                   # (U, C) DL residual per PRB
        g = 10 ** (lb.coupling_db / 10)
        self.g_lin = g                                                     # (U, C) UL large-scale gain
        # power per PRB with m PRBs. The function holds values, not self: referring to the simulation from its own
        # attribute would keep it, with gigabytes of channels, in memory until the garbage collector runs
        p_max = self.p_max_dbm
        open_loop = self.p0_dbm + 10 * math.log10(2 ** self.mu) + self.alpha * self.pl_db
        self.p_ue_prb_dbm = lambda m: np.minimum(p_max - 10 * np.log10(m), open_loop)
        # traffic
        tr = self.traffic
        self.full = tr is None or isinstance(tr, FullBuffer)
        self.pk = None
        if not self.full:
            if isinstance(tr, Packets):
                pk = tr
            else:
                kw = dict(n_cells=C) if isinstance(tr, FTPModel1) else {}
                pk = tr.arrivals(U, self.n_slots * self.slot_s, rng=self.rng, **kw)
            if getattr(pk, "direction", self.direction) == "mixed":
                pk = pk.only(self.direction)
            self.pk = pk.sort()
        # link-adaptation lookup for the scheduler's rate estimate (one RBG)
        thr = self.ab.thresholds_db(int(self.rbg_prb[0]), self.target_bler)
        se = np.array([m.se for m in self.ab.mcs])
        self.lut_thr = np.maximum.accumulate(thr)
        self.lut_se = se
        self.lut_floor = float(self.lut_thr[0] - 10 * math.log10(max(int(self.harq_max_tx), 1)) - 1.0)
        self.re_per_prb = self.ab.n_re(1)

    # ------------------------------------------------------------------ #
    def _attach(self, ch, lb):
        """Serving cells, link strengths (U, C) in dB for ranking the
        interferers, and the serving path loss (dB) for uplink power control.
        ``attach="channel"``: RSRP of BS port 0 (mean over UE elements and
        frequency) from the fast-fading channels of the explicit cells, plus
        the per-layer bias of the link budget; the large-scale coupling only
        picks which sites get explicit channels. Otherwise the link budget's
        serving cells and coupling."""
        net = lb.network
        U, C = lb.coupling_db.shape
        if self.attach == "budget":
            return lb.serving.copy(), lb.coupling_db + 0.0, -lb.coupling_serving_db
        if self.attach != "channel":
            raise ValueError("attach must be 'channel' or 'budget'")
        p_tx = np.array([c.power_dbm for c in net.cells])
        bw = np.array([c.bandwidth for c in net.cells])
        bias = lb.info.get("bias_db") or {}
        b = np.array([bias.get(c.layer, 0.0) for c in net.cells])
        rsrp = np.full((U, C), -np.inf)
        strength = np.full((U, C), -np.inf)
        cl0 = np.full((U, C), np.nan)
        H = ch.response(0.0, freqs=self.freqs)
        for u, h in enumerate(H):                                     # (L_u, S, Nr, Nt)
            cells = np.asarray(ch.links[u])
            p0 = 10 * np.log10((np.abs(h[..., 0]) ** 2).mean((-1, -2)) + 1e-300)
            pall = 10 * np.log10((np.abs(h) ** 2).sum((-1, -2)).mean(-1) + 1e-300)
            cl0[u, cells] = p0
            rsrp[u, cells] = p0 + p_tx[cells] - 10 * np.log10(bw[cells] / 15e3) + b[cells]
            strength[u, cells] = pall + p_tx[cells]
        serving = np.argmax(rsrp, axis=1)
        return serving, strength, -cl0[np.arange(U), serving]

    def _rate_est(self, sinr_db_rbg):
        """Bits per RBG for per-RBG SINR estimates (dB)."""
        i = np.searchsorted(self.lut_thr, sinr_db_rbg, side="right") - 1
        # below the MCS 0 threshold the block needs several (chase-combined) transmissions: the
        # rate falls in proportion to the SINR, so such users are served less but not starved
        low = self.lut_se[0] * 10 ** (np.minimum(sinr_db_rbg - self.lut_thr[0], 0.0) / 10)
        # out of reach even after harq_max_tx combined transmissions (1 dB margin): not scheduled
        low = np.where(sinr_db_rbg < self.lut_floor, 0.0, low)
        se = np.where(i >= 0, self.lut_se[np.maximum(i, 0)], low)
        return se * self.re_per_prb * self.rbg_prb[None, :]

    # -- downlink physical layer --------------------------------------- #
    def _dl_phy(self, H, act, Wc, full: bool):
        """Interference covariance per user and sample, CSI SINR (eigen
        precoder) and the SINR with the serving cell's actual precoder."""
        U, L, S = H.shape[:3]
        Nr = self.Nr
        rbg = self.rbg_of
        a_s = act[:, rbg] if not full else np.ones((act.shape[0], S), bool)          # (C, S)
        R = np.zeros((U, S, Nr, Nr), H.dtype)
        if L > 1:
            ci = self.links[:, 1:]                                                    # (U, L-1)
            Hi = H[:, 1:]
            if full:
                pw = self.p_cell[ci][:, :, None] / self.Nt
                R += np.einsum("uls,ulsrt,ulsqt->usrq", pw.repeat(S, 2).astype(np.float32), Hi, np.conj(Hi))
            else:
                w = Wc[ci]                                                            # (U, L-1, S, Nt)
                z = np.einsum("ulsrt,ulst->ulsr", Hi, w)
                amp = (self.p_cell[ci][:, :, None] * a_s[ci]).astype(np.float32)      # (U, L-1, S)
                R += np.einsum("uls,ulsr,ulsq->usrq", amp, z, np.conj(z))
        res = self.rx_res @ a_s                                                       # (U, S)
        white = res + self.n_ue[:, None]
        idx = np.arange(Nr)
        R[:, :, idx, idx] += white[:, :, None]
        H0 = H[:, 0]                                                                  # (U, S, Nr, Nt)
        v = _dominant_right(H0)
        g = np.einsum("usrt,ust->usr", H0, v)
        p0 = self.p_cell[self.links[:, 0]][:, None]
        csi = p0 * _quad_inv(R, g)
        return R, v, csi

    def _dl_data_sinr(self, H, R, Wc, users):
        H0 = H[users, 0]
        w = Wc[self.links[users, 0]]                                                  # (n, S, Nt)
        g = np.einsum("usrt,ust->usr", H0, w)
        return self.p_cell[self.links[users, 0]][:, None] * _quad_inv(R[users], g)

    # -- uplink physical layer ------------------------------------------ #
    def _ul_phy(self, H, owner, p_prb):
        """Per cell and sample: interference covariance at the BS from the
        users scheduled in the other cells (explicit links with their
        channels, all other cells with their large-scale power, white over
        the BS ports), plus noise; returns (R (C, S, Nt, Nt), mean
        interference per port (C, S))."""
        C = owner.shape[0]
        S, Nt, spr = self.pack.S, self.Nt, self.spr
        R = np.zeros((C, S, Nt, Nt), np.complex64)
        Ires = np.zeros((C, S))
        Hu = H[:, :, :, 0, :]                                                         # (U, L, S, Nt)
        for k in range(self.K):
            src = np.flatnonzero(owner[:, k] >= 0)
            if not src.size:
                continue
            xs = owner[src, k]
            smp = np.arange(k * spr, (k + 1) * spr)
            cells = self.links[xs]                                                    # (n, L)
            keep = cells != src[:, None]
            h = Hu[xs][:, :, smp]                                                     # (n, L, spr, Nt)
            out = np.einsum("n,nlst,nlsq->nlstq", p_prb[xs].astype(np.float32), h, np.conj(h))
            Rk = np.zeros((C, spr, Nt, Nt), np.complex64)
            np.add.at(Rk, cells[keep], out[keep])
            R[:, smp] += Rk
            res = p_prb[xs][:, None] * self.g_lin[xs]                                 # (n, C)
            res[self.linkpos[xs] >= 0] = 0.0
            res[np.arange(len(xs)), src] = 0.0
            Ires[:, smp] = res.sum(0)[:, None]
        idx = np.arange(Nt)
        R[:, :, idx, idx] += Ires[:, :, None]
        I = np.real(np.trace(R, axis1=2, axis2=3)) / Nt
        R[:, :, idx, idx] += self.n_bs[:, None, None]
        return R, I

    # ------------------------------------------------------------------ #
    def run(self) -> SimulationResult:
        self._setup()
        lb, net = self.lb, self.lb.network
        U, C, K, S = len(lb.ues), net.n_cells, self.K, self.pack.S
        ul = self.direction.upper() == "UL"
        rng = self.rng
        serving = self.serving
        users_of = [np.flatnonzero(serving == c) for c in range(C)]
        if ul:
            # power headroom: no more PRBs than the UE can serve at its open-loop power per PRB
            pl = self.pl_db
            target = self.p0_dbm + 10 * math.log10(2 ** self.mu) + self.alpha * pl
            m_max = 10 ** ((self.p_max_dbm - target) / 10)
            ul_cap = np.maximum(1, np.floor(m_max / self.rbg_prb[0])).astype(int) if self.ul_phr else None
            if ul_cap is None:
                ul_cap = np.full(U, K)
        # packets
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
        grid = {int(c): np.full((self.n_slots, K), -1, np.int32) for c in self.record_cells}
        tb_log = {k: [] for k in ("ue", "cell", "slot", "mcs", "tbs", "n_prb", "sinr_db", "n_tx", "ok")}
        pending: list[_TB] = []
        beta = 1.0 / getattr(self.sched, "window", 100.0)
        # initial CSI (all cells transmitting)
        H = self.pack.at_fast(0.0)
        I_avg = None
        csi_hist = deque(maxlen=max(int(self.csi_delay), 1))                      # [0] = CSI of slot n - delay
        if ul:
            p_prb0 = 10 ** (self.p_ue_prb_dbm(float(self.rbg_prb[0])) / 10)
            Hu0 = H[:, 0, :, 0, :]
            gain = np.sum(np.abs(Hu0) ** 2, -1)                                    # (U, S)
            other = serving[:, None] != np.arange(C)[None]
            i0 = (p_prb0[:, None] * self.g_lin * other).sum(0) * (C - 1) / max(U, 1)   # one sender per other cell
            I0 = np.zeros((C, S)) + i0[:, None]
            csi0 = p_prb0[:, None] * gain / (I0[serving] + self.n_bs[serving][:, None])
            csi_hist.append((10 * np.log10(np.maximum(csi0, 1e-30)), None))
        else:
            Wc0 = np.zeros((C, S, self.Nt), H.dtype)
            _, v0, csi0 = self._dl_phy(H, np.ones((C, K), bool), Wc0, full=True)
            csi_hist.append((10 * np.log10(np.maximum(csi0, 1e-30)), v0))

        for n in range(self.n_slots):
            t = n * self.slot_s
            # ---- arrivals and expiry ----
            if buf is not None:
                buf.arrive(t, self.drop_expired)
            need = np.full(U, np.inf) if self.full else buf.unsent.copy()
            csi_db, csi_v = csi_hist[0]
            # ---- scheduling ----
            owner = np.full((C, K), -1)
            new_tbs: list[_TB] = []
            due = [tb for tb in pending if tb.due <= n]
            due.sort(key=lambda tb: tb.first)
            for tb in due:
                free = owner[tb.c] < 0
                if free.sum() < len(tb.rbgs):
                    tb.due = n + 1
                    continue
                ks = np.flatnonzero(free)
                rb_db = csi_db[tb.u].reshape(K, self.spr).mean(1)
                ks = np.sort(ks[np.argsort(-rb_db[ks], kind="stable")][:len(tb.rbgs)])
                tb.rbgs = ks
                owner[tb.c, ks] = tb.u
                new_tbs.append(tb)
            repeated = np.zeros(U)                          # PRBs that a user's repeated blocks take in this slot
            for tb in new_tbs:
                repeated[tb.u] += self.rbg_prb[tb.rbgs].sum()
            for c in range(C):
                cand = users_of[c]
                if not cand.size:
                    continue
                cand = cand[need[cand] > 0]
                if not cand.size:
                    continue
                free = owner[c] < 0
                if not free.any():
                    continue
                cap = None
                if ul:                      # no new block without power left next to the user's repeated blocks
                    cap = ul_cap[cand] - np.ceil(repeated[cand] / self.rbg_prb[0]).astype(int)
                    cand, cap = cand[cap > 0], cap[cap > 0]
                    if not cand.size:
                        continue
                rb_db = csi_db[cand].reshape(len(cand), K, self.spr).mean(2) + olla[cand][:, None]
                rate = self._rate_est(rb_db)
                alloc = self.sched.allocate(cand, rate, avg[cand], last[cand], need[cand], free,
                                            cap)
                for i in np.unique(alloc[alloc >= 0]):
                    u = int(cand[i])
                    ks = np.flatnonzero(alloc == i)
                    n_prb = int(self.rbg_prb[ks].sum())
                    samples = (ks[:, None] * self.spr + np.arange(self.spr)).ravel()
                    est = 10 ** (csi_db[u, samples] / 10)
                    if ul:                      # CSI is for one RBG at the nominal power; power per PRB of this allocation
                        est = est * 10 ** ((self.p_ue_prb_dbm(n_prb + repeated[u])[u]
                                            - self.p_ue_prb_dbm(float(self.rbg_prb[0]))[u]) / 10)
                    mcs, tbs, _ = self.ab.select_mcs(est, n_prb, self.target_bler, olla[u],
                                                     max_bits=None if self.full else need[u])
                    if tbs <= 0:
                        continue
                    bits = float(tbs) if self.full else float(min(tbs, need[u]))
                    segs = None
                    if not self.full:
                        segs, bits = buf.take(u, bits, need)
                    tb = _TB(u, c, mcs, tbs, n_prb, ks, segs, bits, n)
                    owner[c, ks] = u
                    new_tbs.append(tb)
            # ---- physical layer ----
            H = self.pack.at_fast(t)
            act = owner >= 0
            rbg_used += act.mean(1)
            prb_used += (act * self.rbg_prb[None, :]).sum(1) / self.nprb
            for c, g in grid.items():
                g[n] = owner[c]
            if ul:
                m_rb = np.zeros(U)           # all blocks of a user (new and repeated) share its maximum power
                for tb in new_tbs:
                    m_rb[tb.u] += self.rbg_prb[tb.rbgs].sum()
                p_prb = 10 ** (self.p_ue_prb_dbm(np.maximum(m_rb, 1.0)) / 10)
                R, I = self._ul_phy(H, owner, p_prb)
                Hu = H[:, 0, :, 0, :]
                for tb in new_tbs:
                    samples = (tb.rbgs[:, None] * self.spr + np.arange(self.spr)).ravel()
                    h = Hu[tb.u, samples]                                             # (n_s, Nt)
                    Rc = R[tb.c, samples]
                    tb._sinr = p_prb[tb.u] * _quad_inv(Rc, h)
                # CSI for the next slots: SRS-based channel with the interference averaged over
                # ``ul_interference_window`` slots (it changes every slot with the users scheduled)
                a = 1.0 / max(self.ul_interference_window, 1.0)
                I_avg = I if I_avg is None else (1 - a) * I_avg + a * I
                p_nom = 10 ** (self.p_ue_prb_dbm(float(self.rbg_prb[0])) / 10)
                gain = np.sum(np.abs(Hu) ** 2, -1)
                csi = p_nom[:, None] * gain / (I_avg[serving] + self.n_bs[serving][:, None])
                csi_hist.append((10 * np.log10(np.maximum(csi, 1e-30)), None))
            else:
                Wc = np.zeros((C, S, self.Nt), H.dtype)
                for tb in new_tbs:
                    samples = (tb.rbgs[:, None] * self.spr + np.arange(self.spr)).ravel()
                    if csi_v is not None:
                        Wc[tb.c, samples] = csi_v[tb.u, samples]
                    else:
                        Wc[tb.c, samples] = 1.0 / math.sqrt(self.Nt)
                full = self.csi_interference == "full"
                R, v, csi = self._dl_phy(H, act, Wc, full=False)
                if full:
                    _, v, csi = self._dl_phy(H, act, Wc, full=True)
                sched_users = np.array(sorted({tb.u for tb in new_tbs}), int)
                if sched_users.size:
                    sd = self._dl_data_sinr(H, R, Wc, sched_users)
                    pos = {int(u): i for i, u in enumerate(sched_users)}
                    for tb in new_tbs:
                        samples = (tb.rbgs[:, None] * self.spr + np.arange(self.spr)).ravel()
                        tb._sinr = sd[pos[tb.u], samples]
                csi_hist.append((10 * np.log10(np.maximum(csi, 1e-30)), v))
            # ---- decoding, HARQ, outer loop ----
            got = np.zeros(U)
            for tb in new_tbs:
                s_new = np.asarray(tb._sinr, float)
                tb.acc = s_new if tb.acc is None else tb.acc + s_new
                tb.tx += 1
                m = self.ab.mcs[tb.mcs]
                eff = self.ab.effective_sinr(tb.acc, m.qm)
                p_err = float(self.ab.bler(eff, tb.mcs, tb.tbs, self.ab.n_re(tb.n_prb)))
                ack = rng.random() >= p_err
                u = tb.u
                if tb.tx == 1:
                    first_tx[u] += 1
                    first_nack[u] += not ack
                    if ack or tb.mcs > self.ab.mcs[0].index:    # no lower MCS to back off to
                        olla[u] = self.olla.update(olla[u], ack)
                    served[u] += 1
                    last[u] = n
                if ack:
                    got[u] += tb.bits
                    if tb.segs is not None:
                        buf.acked(u, tb.segs, t + self.slot_s)
                    if tb in pending:
                        pending.remove(tb)
                    self._log(tb_log, tb, n, eff, ok=True)
                elif tb.tx >= self.harq_max_tx:
                    if tb.segs is not None:
                        buf.failed(u, tb.segs)
                    if tb in pending:
                        pending.remove(tb)
                    self._log(tb_log, tb, n, eff, ok=False)
                else:
                    tb.due = n + self.harq_rtt
                    if tb not in pending:
                        pending.append(tb)
                if tb.tx == 1:
                    tb._eff1 = eff
            delivered += got
            slot_bits[n] = got.sum()
            avg = (1 - beta) * avg + beta * got
        res_pk = buf.result() if buf is not None else None
        tb = {k: np.array(v) for k, v in tb_log.items()}
        cfg = dict(scheduler=self.sched.name, abstraction=type(self.ab).__name__, scs=self.scs_, n_prb=self.nprb,
                   rbg=int(self.rbg_prb[0]), n_rbg=self.K, n_links=self.L, Nr=self.Nr, Nt=self.Nt,
                   csi_delay=self.csi_delay, csi_interference=self.csi_interference,
                   harq_max_tx=self.harq_max_tx, harq_rtt=self.harq_rtt, full_buffer=self.full,
                   tb_in_flight=len(pending), bandwidth_hz=float(net.cells[0].bandwidth), n_cells=C,
                   attach=self.attach)
        return SimulationResult(self.direction.upper(), self.n_slots, self.slot_s, serving.copy(), delivered, served,
                                first_tx, first_nack, olla, tb, res_pk, rbg_used / self.n_slots, slot_bits, cfg,
                                grid, prb_used / self.n_slots)

    @staticmethod
    def _log(log, tb, n, eff, ok):
        log["ue"].append(tb.u)
        log["cell"].append(tb.c)
        log["slot"].append(tb.first)
        log["mcs"].append(tb.mcs)
        log["tbs"].append(tb.tbs)
        log["n_prb"].append(tb.n_prb)
        log["sinr_db"].append(10 * math.log10(max(getattr(tb, "_eff1", eff), 1e-30)))
        log["n_tx"].append(tb.tx)
        log["ok"].append(ok)
