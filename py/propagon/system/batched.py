"""The System loop batched on the GPU, and differentiable network utilities.

System 3.1, part 2.

:class:`BatchedSimulation` runs the downlink slot loop of
:class:`~propagon.system.SystemSimulation` for ``B`` independent networks
(user drops, seeds or what-if variants of one network) at once, with every
step as an array operation over drops, cells, users, resource-block groups
and antennas: channel synthesis from the rays (or the ray-traced paths) of
every link, eigen-beamforming with the delayed CSI, MMSE-IRC SINR with the
precoders the other cells actually use in that slot, proportional-fair /
round-robin / max-rate scheduling per RBG, HARQ with chase combining and
retransmissions first, outer-loop link adaptation, MIESM effective SINR and
BLER, and optional alpha-fair downlink power control. It runs on NumPy or on
PyTorch (CPU or CUDA; ``backend="torch", device="cuda"``). The per-drop
setup (attachment, explicit links, residual interference, rate tables) is
the reference simulator's own, so both give the same statistics; random
draws come from one NumPy generator, so NumPy and PyTorch runs of the same
seed agree to rounding.

Differentiable pieces (PyTorch autograd):

* :func:`expected_goodput` - expected bits of a transmission, maximised over
  the MCS table, TBS x (1 - BLER(effective SINR)), differentiable in the
  per-sample SINRs (the MIESM mapping and the BLER curve are smooth);
* :func:`fair_power_allocation` - alpha-fair downlink power split among the
  users of each cell (KKT conditions solved by bisection, batched);
* :func:`network_utility` - sum of log (or alpha-fair) expected rates of a
  network from its channels and powers, to optimise transmit powers, antenna
  tilts or, with :class:`propagon.difftrace.DiffTracer`, site positions by
  gradient ascent (:func:`optimize_sites`).

Sionna SYS offers the same building blocks (PHY abstraction, link
adaptation, PF scheduler, power control) as PyTorch modules that a user
assembles into a loop; here the whole loop is one call, with the 3GPP
system-level procedures of the reference simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .abstraction import (
    _SNR_DB,
    MIESMAbstraction,
    _bicm_curves,
    _bicm_inverse_grid,
    code_blocks,
)
from .simulation import SimulationResult, SystemSimulation

__all__ = ["BatchedSimulation", "BatchedResult", "expected_goodput", "fair_power_allocation",
           "network_utility", "coverage_utility", "optimize_sites", "SiteOptimization"]


# --------------------------------------------------------------------------- #
# array shim: NumPy or PyTorch
# --------------------------------------------------------------------------- #

class _Ops:
    def __init__(self, backend: str = "numpy", device=None, precision: str = "double"):
        self.name = backend
        double = precision == "double"
        if backend == "torch":
            import torch
            self.t = torch
            self.xp = torch
            self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.f = torch.float64 if double else torch.float32
            self.c = torch.complex128 if double else torch.complex64
            self.i = torch.int64
            self.b = torch.bool
        elif backend == "numpy":
            self.xp = np
            self.dev = None
            self.f = np.float64 if double else np.float32
            self.c = np.complex128 if double else np.complex64
            self.i = np.int64
            self.b = np.bool_
        else:
            raise ValueError("backend must be 'numpy' or 'torch'")

    @property
    def torch(self) -> bool:
        return self.name == "torch"

    def arr(self, a, kind="f"):
        dt = dict(f=self.f, c=self.c, i=self.i, b=self.b)[kind]
        if self.torch:
            if isinstance(a, self.t.Tensor):
                return a.to(device=self.dev, dtype=dt)
            return self.t.as_tensor(np.asarray(a), device=self.dev).to(dt)
        return np.asarray(a).astype(dt, copy=False)

    def zeros(self, shape, kind="f"):
        dt = dict(f=self.f, c=self.c, i=self.i, b=self.b)[kind]
        if self.torch:
            return self.t.zeros(tuple(shape), dtype=dt, device=self.dev)
        return np.zeros(shape, dt)

    def full(self, shape, val, kind="f"):
        dt = dict(f=self.f, c=self.c, i=self.i, b=self.b)[kind]
        if self.torch:
            return self.t.full(tuple(shape), val, dtype=dt, device=self.dev)
        return np.full(shape, val, dt)

    def np(self, a):
        if self.torch:
            return a.detach().cpu().numpy()
        return np.asarray(a)

    def argmax(self, a, axis):
        return self.t.argmax(a, dim=axis) if self.torch else np.argmax(a, axis=axis)

    def gather(self, a, idx, axis):
        if self.torch:
            return self.t.gather(a, axis, idx)
        return np.take_along_axis(a, idx, axis=axis)

    def argsort(self, a, axis=-1, descending=False):
        if self.torch:
            return self.t.argsort(a, dim=axis, descending=descending, stable=True)
        return np.argsort(-a if descending else a, axis=axis, kind="stable")

    def cumsum(self, a, axis):
        return self.t.cumsum(a, dim=axis) if self.torch else np.cumsum(a, axis=axis)

    def clip(self, a, lo=None, hi=None):
        return self.t.clamp(a, lo, hi) if self.torch else np.clip(a, lo, hi)

    def any(self, a, axis):
        return a.any(axis) if not self.torch else self.t.any(a, dim=axis)

    def expj(self, x):
        if self.torch:
            return self.t.polar(self.t.ones_like(x), x)
        return np.exp(1j * x)

    def erfc(self, x):
        if self.torch:
            return self.t.special.erfc(x)
        try:
            from scipy.special import erfc
            return erfc(x)
        except ImportError:                                               # pragma: no cover
            return np.vectorize(math.erfc, otypes=[float])(x)

    def nz(self, a):
        return self.t.nonzero(a, as_tuple=True) if self.torch else np.nonzero(a)

    def f_(self, a):
        return a.to(self.f) if self.torch else a.astype(self.f)

    def i_(self, a):
        return a.to(self.i) if self.torch else a.astype(np.int64)

    def sync(self):
        if self.torch and self.dev.type == "cuda":
            self.t.cuda.synchronize()


# --------------------------------------------------------------------------- #
# MIESM / BLER tables on the device
# --------------------------------------------------------------------------- #

class _Abstraction:
    """MIESM effective SINR and BLER of :class:`MIESMAbstraction` as array
    operations, with the thresholds, TBS and code-block tables of every
    allocation size 1..n_prb precomputed."""

    def __init__(self, ab: MIESMAbstraction, n_prb_max: int, target_bler: float, ops: _Ops):
        if not isinstance(ab, MIESMAbstraction):
            raise TypeError("the batched loop needs a MIESMAbstraction (or subclass)")
        self.ab, self.o = ab, ops
        mcs = ab.mcs
        self.n_mcs = len(mcs)
        self.qm = np.array([m.qm for m in mcs])
        self.qms = sorted(set(self.qm.tolist()))
        self.rate = np.array([m.rate for m in mcs])
        self.se = np.array([m.se for m in mcs])
        N = int(n_prb_max)
        thr = np.full((N + 1, self.n_mcs), np.inf)
        tbs = np.zeros((N + 1, self.n_mcs))
        n_cb = np.ones((N + 1, self.n_mcs))
        k_cb = np.ones((N + 1, self.n_mcs))
        n_bits = np.ones((N + 1, self.n_mcs))
        for n in range(1, N + 1):
            thr[n] = ab.thresholds_db(n, target_bler)
            tbs[n] = ab.tbs_list(n)
            re = ab.n_re(n)
            for j, m in enumerate(mcs):
                c, k = code_blocks(int(tbs[n, j]), float(m.rate))
                n_cb[n, j], k_cb[n, j] = c, k
                n_bits[n, j] = max(m.qm * re / c, 1.0)
        a = ops.arr
        self.thr, self.tbs = a(thr), a(tbs)
        self.n_cb, self.k_cb, self.n_bits = a(n_cb), a(k_cb), a(n_bits)
        self.qm_t = a(self.qm, "i")
        self.x0, self.dx, self.nx = float(_SNR_DB[0]), float(_SNR_DB[1] - _SNR_DB[0]), len(_SNR_DB)
        self.tab = {}
        for q in self.qms:
            C, V = _bicm_curves(int(q))
            Ck, xk = _bicm_inverse_grid(int(q))
            self.tab[q] = (a(C), a(V), a(Ck), a(xk))
        self.impl = float(ab.impl_loss_db)

    def _interp_u(self, x, y):
        o = self.o
        p = o.clip((x - self.x0) / self.dx, 0.0, self.nx - 1.0)
        i = o.clip(o.xp.floor(p), 0, self.nx - 2)
        f = p - i
        i = i.long() if o.torch else i.astype(np.int64)
        return y[i] * (1 - f) + y[i + 1] * f

    def _interp_s(self, c, xs, ys):
        o = self.o
        n = xs.shape[0]
        j = o.xp.searchsorted(xs, c.contiguous() if o.torch else c)
        j = o.clip(j, 1, n - 1)
        x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        f = o.clip((c - x0) / (x1 - x0), 0.0, 1.0)
        return y0 + f * (y1 - y0)

    def db(self, s):
        return 10.0 * self.o.xp.log10(self.o.clip(s, 1e-30, None))

    def eff_db(self, sinr, mask, q):
        """MIESM effective SINR (dB) of the masked samples (..., S) for Q_m = q."""
        C, _, Ck, xk = self.tab[q]
        ci = self._interp_u(self.db(sinr), C)
        w = mask.to(ci.dtype) if self.o.torch else mask.astype(ci.dtype)
        cm = (ci * w).sum(-1) / self.o.clip(w.sum(-1), 1e-30, None)
        shp = cm.shape
        return self._interp_s(cm.reshape(-1), Ck, xk).reshape(shp)

    def bler(self, eff_db, mcs, nprb):
        """TB error probability at effective SINR (dB) for MCS and PRB counts (same shapes)."""
        o = self.o
        x = eff_db - self.impl
        c = o.zeros(x.shape)
        v = o.zeros(x.shape)
        qm = self.qm_t[mcs]
        for q in self.qms:
            C, V, _, _ = self.tab[q]
            sel = qm == q
            c = o.xp.where(sel, self._interp_u(x, C), c)
            v = o.xp.where(sel, self._interp_u(x, V), v)
        n = self.n_bits[nprb, mcs]
        k = self.k_cb[nprb, mcs]
        ncb = self.n_cb[nprb, mcs]
        z = (n * c - k + 0.5 * o.xp.log2(n)) / o.xp.sqrt(o.clip(n * v, 1e-30, None))
        p_cb = 0.5 * o.erfc(z / math.sqrt(2.0))
        return 1.0 - (1.0 - p_cb) ** ncb

    def select(self, sinr, mask, nprb, offset_db):
        """Link adaptation per row: highest MCS whose threshold over ``nprb``
        PRBs lies below the effective SINR + offset. Returns (mcs, tbs)."""
        o = self.o
        E = o.zeros(tuple(nprb.shape) + (self.n_mcs,))
        for q in self.qms:
            e = self.eff_db(sinr, mask, q) + offset_db
            cols = np.flatnonzero(self.qm == q)
            for j in cols:
                E[..., j] = e
        thr = self.thr[nprb]                                               # (..., n_mcs)
        ok = E >= thr
        rev = ok.flip(-1) if o.torch else ok[..., ::-1]
        last = self.n_mcs - 1 - o.argmax(o.i_(rev), -1)
        idx = o.xp.where(o.any(ok, -1), last, 0 * last)
        tb = o.gather(self.tbs[nprb], idx[..., None], -1)[..., 0]
        return idx, tb


# --------------------------------------------------------------------------- #
# linear algebra helpers (both backends)
# --------------------------------------------------------------------------- #

def _dominant_right(o: _Ops, H):
    Nr, Nt = H.shape[-2:]
    xp = o.xp
    if Nt == 1:
        return o.full(tuple(H.shape[:-2]) + (1,), 1.0, "c")
    nrm = xp.sqrt((xp.abs(H) ** 2).sum(-1).sum(-1))[..., None, None]
    H = H / o.clip(nrm, 1e-300, None)
    if Nr == 1:
        v = xp.conj(H[..., 0, :])
    elif Nr == 2:
        Hc = xp.conj(H)
        p = (xp.abs(H[..., 0, :]) ** 2).sum(-1)
        r = (xp.abs(H[..., 1, :]) ** 2).sum(-1)
        q = (H[..., 0, :] * Hc[..., 1, :]).sum(-1)
        lam = 0.5 * (p + r) + xp.sqrt(0.25 * (p - r) ** 2 + xp.abs(q) ** 2)
        small = xp.abs(q) < 1e-12 * o.clip(p + r, 1e-300, None)
        one = o.full(q.shape, 1.0, "c")
        zero = o.zeros(q.shape, "c")
        u0 = xp.where(small, xp.where(p >= r, one, zero), q)
        lp = (lam - p).to(o.c) if o.torch else (lam - p).astype(o.c)
        u1 = xp.where(small, xp.where(p >= r, zero, one), lp)
        v = Hc[..., 0, :] * u0[..., None] + Hc[..., 1, :] * u1[..., None]
    else:
        A = xp.einsum("...rt,...rq->...tq", xp.conj(H), H)
        v = xp.conj(H[..., 0, :])
        for _ in range(6):
            v = xp.einsum("...ij,...j->...i", A, v)
            v = v / o.clip(xp.sqrt((xp.abs(v) ** 2).sum(-1)), 1e-300, None)[..., None]
    v = v / o.clip(xp.sqrt((xp.abs(v) ** 2).sum(-1)), 1e-300, None)[..., None]
    return v


def _quad_inv(o: _Ops, R, g):
    """g^H R^-1 g (real) for Hermitian R (..., N, N), g (..., N)."""
    xp = o.xp
    N = R.shape[-1]
    if N == 1:
        return xp.abs(g[..., 0]) ** 2 / xp.real(R[..., 0, 0])
    if N == 2:
        a, d, b = xp.real(R[..., 0, 0]), xp.real(R[..., 1, 1]), R[..., 0, 1]
        det = o.clip(a * d - xp.abs(b) ** 2, 1e-300, None)
        g0, g1 = g[..., 0], g[..., 1]
        return (d * xp.abs(g0) ** 2 + a * xp.abs(g1) ** 2 - 2 * xp.real(b * xp.conj(g0) * g1)) / det
    x = xp.linalg.solve(R, g[..., None])[..., 0]
    return xp.real((xp.conj(g) * x).sum(-1))


# --------------------------------------------------------------------------- #
# channels of every drop at slot times
# --------------------------------------------------------------------------- #

class _PackChannels:
    """Channels (B, U, L, S, Nr, Nt) at time t from the ray tables of the
    reference simulator's :class:`_ChannelPack` of every drop."""

    def __init__(self, packs, ops: _Ops):
        self.o = ops
        self.packs = packs
        p0 = packs[0]
        self.U, self.L, self.S, self.Nr, self.Nt = p0.U, p0.L, p0.S, p0.Nr, p0.Nt
        if ops.torch:
            B = len(packs)
            G = max(p.G for p in packs)
            UL = self.U * self.L
            Cs, nus, gidx, Es = [], [], [], []
            for b, p in enumerate(packs):
                sizes = np.diff(np.r_[p.starts, len(p.C)])
                grp = np.repeat(np.arange(len(p.starts)), sizes)
                gpos = p.gpos[grp]                                    # padded group slot u*L*G_b + l*G_b + g
                link, g = gpos // p.G, gpos % p.G
                gidx.append(b * UL * G + link * G + g)
                Cs.append(p.C)
                nus.append(p.nu)
                E = np.zeros((UL, self.S, G), np.complex128)
                E[:, :, :p.G] = p.E
                Es.append(E)
            self.G = G
            self.C = ops.arr(np.concatenate(Cs), "c")
            self.nu = ops.arr(np.concatenate(nus), "f")
            self.gidx = ops.arr(np.concatenate(gidx), "i")
            self.E = ops.arr(np.stack(Es).reshape(B * UL, self.S, G), "c")
            self.B = B

    def at(self, t: float):
        o = self.o
        if not o.torch:
            H = np.stack([p.at(t) for p in self.packs])
            return H.astype(o.c, copy=False)
        w = o.expj(2 * math.pi * t * self.nu).to(o.c)
        K = self.C.shape[1]
        g = o.t.zeros((self.B * self.U * self.L * self.G, K), dtype=o.c, device=o.dev)
        g.index_add_(0, self.gidx, self.C * w[:, None])
        H = o.t.matmul(self.E, g.view(self.B * self.U * self.L, self.G, K))
        return H.view(self.B, self.U, self.L, self.S, self.Nr, self.Nt)


class _ArrayChannels:
    """Channels given per slot: an array (T, B, U, L, S, Nr, Nt) or a callable
    of the slot index returning (B, U, L, S, Nr, Nt)."""

    def __init__(self, H, ops: _Ops, slot_s: float):
        self.o, self.H, self.slot_s = ops, H, slot_s

    def at(self, t: float):
        n = int(round(t / self.slot_s))
        h = self.H(n) if callable(self.H) else self.H[min(n, len(self.H) - 1)]
        return self.o.arr(h, "c")


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #

@dataclass
class BatchedResult:
    """Per-drop results of a :class:`BatchedSimulation` (NumPy arrays with a
    leading drop axis ``B``). :meth:`results` gives one
    :class:`~propagon.system.SimulationResult` per drop (``tb`` holds the MCS
    of every first transmission only), so :meth:`SimulationResult.summary`
    and :func:`~propagon.system.kpis` work unchanged. ``trace``: with
    ``record=True``, per slot and user (T, B, U) arrays ``mcs``, ``eff_db``
    (effective SINR of the transmission), ``ack``, ``bits``, ``scheduled``,
    ``n_prb``; ``grid`` (T, B, C, K) user per RBG."""

    n_slots: int
    slot_s: float
    serving: np.ndarray
    delivered_bits: np.ndarray
    served_slots: np.ndarray
    first_tx: np.ndarray
    first_nack: np.ndarray
    olla_db: np.ndarray
    rbg_use: np.ndarray
    prb_use: np.ndarray
    slot_bits: np.ndarray
    mcs_hist: np.ndarray
    config: dict
    trace: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)

    @property
    def n_drops(self) -> int:
        return self.delivered_bits.shape[0]

    def results(self) -> list:
        out = []
        for b in range(self.n_drops):
            mcs = np.repeat(np.arange(self.mcs_hist.shape[1]), self.mcs_hist[b].astype(int))
            out.append(SimulationResult("DL", self.n_slots, self.slot_s, self.serving[b], self.delivered_bits[b],
                                        self.served_slots[b], self.first_tx[b], self.first_nack[b], self.olla_db[b],
                                        dict(mcs=mcs), None, self.rbg_use[b], self.slot_bits[b], dict(self.config),
                                        {}, self.prb_use[b]))
        return out

    def summaries(self) -> list:
        return [r.summary() for r in self.results()]

    def pooled(self) -> dict:
        """Statistics over all drops together (users of every drop pooled)."""
        tp = self.delivered_bits / (self.n_slots * self.slot_s) / 1e6
        C = self.rbg_use.shape[1]
        return dict(drops=int(self.n_drops), users=int(tp.size),
                    cell_throughput_mbps=float(tp.sum() / (C * self.n_drops)),
                    user_throughput_mbps=dict(mean=float(tp.mean()), p5=float(np.percentile(tp, 5)),
                                              p50=float(np.percentile(tp, 50)), p95=float(np.percentile(tp, 95))),
                    initial_bler=float(self.first_nack.sum() / max(self.first_tx.sum(), 1)),
                    rbg_use=float(self.rbg_use.mean()),
                    mean_mcs=float((self.mcs_hist.sum(0) * np.arange(self.mcs_hist.shape[1])).sum()
                                   / max(self.mcs_hist.sum(), 1)))


# --------------------------------------------------------------------------- #
# the batched loop
# --------------------------------------------------------------------------- #

@dataclass
class BatchedSimulation:
    """Downlink full-buffer slot loop of ``B`` networks at once.

    ``lbs``: a list of link budgets with the same numbers of users and cells
    (for example the drops of one preset, or one network with several
    seeds); ``channels``: optional list of their channels
    (:class:`~propagon.system.NetworkChannel`,
    :class:`~propagon.system.rtnet.RTNetworkChannel`), default the TR 38.901
    fast-fading channels of :class:`SystemSimulation`. ``slot_channels``:
    instead of rays, the channel of every slot as an array (T, B, U, L, S,
    Nr, Nt) or a callable of the slot index, with ``links (B, U, L)`` the
    cell of each link (link 0 serving) - for example from
    :func:`~propagon.system.rtnet.rt_trajectory`. ``backend``: ``"numpy"``
    or ``"torch"``; ``device``: ``"cpu"``, ``"cuda"``, ...; ``precision``:
    ``"single"`` or ``"double"``. ``power_control``: ``"equal"`` (every
    RBG at the cell's power per PRB) or ``"fair"`` (the cell's power split
    among its scheduled users by :func:`fair_power_allocation` with
    ``fairness`` alpha; the CSI SINR of each user sets its gain). ``record``:
    keep per-slot traces. ``carriers=True``: the batch items are component
    carriers of one network serving the same users (carrier aggregation,
    :mod:`propagon.system.carriers`): the proportional-fair metric of every
    carrier divides by the user's throughput summed over all carriers, so
    the scheduler is joint across carriers. ``active`` (B, U) bool: users that
    may be scheduled on each batch item (for example the CA-capable users on
    secondary carriers). The other arguments are those of
    :class:`SystemSimulation` (DL, full buffer) and mean the same."""

    lbs: list
    channels: list | None = None
    n_slots: int = 200
    scheduler: str = "pf"
    backend: str = "numpy"
    device: str | None = None
    precision: str = "double"
    power_control: str = "equal"
    fairness: float = 1.0
    record: bool = False
    slot_channels: object = None
    links: np.ndarray | None = None
    pf_window: float = 100.0
    seed: int | None = 0
    sim_kw: dict = field(default_factory=dict)
    carriers: bool = False
    active: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    def _setup(self):
        o = self.o = _Ops(self.backend, self.device, self.precision)
        rng = np.random.default_rng(self.seed)
        self.rng = rng
        chs = self.channels or [None] * len(self.lbs)
        kw = dict(self.sim_kw)
        kw.setdefault("n_slots", self.n_slots)
        if self.slot_channels is not None:
            kw["attach"] = "budget"
        sims = []
        for b, (lb, ch) in enumerate(zip(self.lbs, chs)):
            if self.slot_channels is not None:
                ch = _NoChannel(lb)
            s = SystemSimulation(lb, channel=ch, direction="DL", scheduler="pf",
                                 seed=int(rng.integers(1 << 31)), **kw)
            s._setup()
            sims.append(s)
        self.sims = sims
        s0 = sims[0]
        for s in sims[1:]:
            if (s.K, s.pack.S, s.Nr, s.Nt, len(s.serving)) != (s0.K, s0.pack.S, s0.Nr, s0.Nt, len(s0.serving)):
                raise ValueError("all drops need the same numbers of users, RBGs, samples and antennas")
            if s.L != s0.L and self.slot_channels is None:
                raise ValueError("all drops need the same number of explicit links (n_links)")
        self.B, self.U = len(sims), len(s0.serving)
        self.C = s0.lb.network.n_cells
        self.K, self.spr, self.S = s0.K, s0.spr, s0.pack.S
        self.Nr, self.Nt = s0.Nr, s0.Nt
        self.slot_s = s0.slot_s
        a = o.arr
        if self.slot_channels is not None:
            links = np.asarray(self.links if self.links is not None else
                               np.broadcast_to(np.arange(self.C), (self.B, self.U, self.C)), int)
            # serving cell first
            srv = links[:, :, 0]
            self.ch = _ArrayChannels(self.slot_channels, o, self.slot_s)
            self.L = links.shape[2]
            h0 = self.ch.at(0.0)
            if tuple(h0.shape[:4]) != (self.B, self.U, self.L, self.S):
                raise ValueError(f"slot channels must be (B, U, L, S, Nr, Nt) = ({self.B}, {self.U}, {self.L}, "
                                 f"{self.S}, Nr, Nt); got {tuple(h0.shape)}")
            self.Nr, self.Nt = int(h0.shape[4]), int(h0.shape[5])
            rx_res = np.zeros((self.B, self.U, self.C))
            for b, s in enumerate(sims):
                rx = 10 ** (s.lb.rx_dbm / 10) / s.nprb
                for u in range(self.U):
                    rx[u, links[b, u]] = 0.0
                rx_res[b] = rx
            serving = srv
        else:
            links = np.stack([s.links for s in sims])
            self.L = s0.L
            self.ch = _PackChannels([s.pack for s in sims], o)
            rx_res = np.stack([s.rx_res for s in sims])
            serving = np.stack([s.serving for s in sims])
        self.links_np, self.serving_np = links, serving
        self.links, self.serving = a(links, "i"), a(serving, "i")
        self.p_cell = a(np.stack([s.p_cell for s in sims]))                   # (B, C) mW per PRB
        self.n_ue = a(np.stack([s.n_ue for s in sims]))                       # (B, U)
        self.rx_res = a(rx_res)                                               # (B, U, C)
        self.rbg_prb = a(s0.rbg_prb, "i")
        self.rbg_of = a(s0.rbg_of, "i")
        self.rbg_prb_f = a(s0.rbg_prb)
        self.lut_thr, self.lut_se = a(s0.lut_thr), a(s0.lut_se)
        self.lut_floor, self.re_per_prb = float(s0.lut_floor), float(s0.re_per_prb)
        self.nprb = int(s0.nprb)
        self.ab = _Abstraction(s0.ab, self.nprb, s0.target_bler, o)
        self.target_bler = float(s0.target_bler)
        self.olla_up = s0.olla.step_db * s0.target_bler / (1 - s0.target_bler)
        self.olla_dn, self.olla_lo, self.olla_hi = s0.olla.step_db, s0.olla.min_db, s0.olla.max_db
        self.harq_max_tx, self.harq_rtt, self.csi_delay = int(s0.harq_max_tx), int(s0.harq_rtt), int(s0.csi_delay)
        self.csi_full = s0.csi_interference == "full"
        # cell membership mask (B, C, U)
        self.member = a(serving[:, None, :] == np.arange(self.C)[None, :, None], "b")

    @classmethod
    def from_trajectory(cls, traj, **kw) -> BatchedSimulation:
        """A one-drop run on the re-traced channels of
        :func:`~propagon.system.rtnet.rt_trajectory`: every user stays with
        the cell it attached to at the start (strongest RSRP), every cell is an
        explicit link, and the channel of slot ``n`` is ``traj.H[n]``. The run
        needs the same resource layout as the trajectory: ``rt_trajectory``
        uses the reference simulator's PRBs and samples per RBG by default."""
        lb = traj.lb
        U, C = lb.coupling_db.shape
        others = np.argsort(-lb.coupling_db, axis=1, kind="stable")
        links = np.stack([np.r_[lb.serving[u], others[u][others[u] != lb.serving[u]]] for u in range(U)])
        uu = np.arange(U)[:, None]

        def slot(n):
            return traj.H[min(n, traj.n_slots - 1)][uu, links][None]
        kw.setdefault("n_slots", traj.n_slots)
        sim_kw = dict(kw.pop("sim_kw", {}))
        sim_kw.setdefault("samples_per_rbg", traj.samples_per_rbg)
        sim_kw.setdefault("n_prb", traj.n_prb)
        sim_kw.setdefault("scs", traj.scs)
        return cls([lb], slot_channels=slot, links=links[None], sim_kw=sim_kw, **kw)

    # ------------------------------------------------------------------ #
    def _rate_est(self, rb_db):
        o, xp = self.o, self.o.xp
        i = xp.searchsorted(self.lut_thr, rb_db.contiguous() if o.torch else rb_db, right=True) - 1 \
            if o.torch else np.searchsorted(self.lut_thr, rb_db, side="right") - 1
        low = self.lut_se[0] * 10 ** (o.clip(rb_db - self.lut_thr[0], None, 0.0) / 10)
        low = xp.where(rb_db < self.lut_floor, 0.0 * low, low)
        se = xp.where(i >= 0, self.lut_se[o.clip(i, 0, None)], low)
        return se * self.re_per_prb * self.rbg_prb_f

    def _phy(self, H, act_s, Wc, pw_s):
        """Interference covariance (B, U, S, Nr, Nr), eigen precoders and CSI
        SINR. ``act_s (B, C, S)`` cell active per sample, ``Wc (B, C, S, Nt)``
        precoders, ``pw_s (B, C, S)`` power per PRB of each cell."""
        o, xp = self.o, self.o.xp
        B, U, L, S = H.shape[:4]
        Nr = self.Nr
        R = o.zeros((B, U, S, Nr, Nr), "c")
        bidx = o.arr(np.arange(B), "i")[:, None, None]
        if L > 1:
            ci = self.links[:, :, 1:]                                          # (B, U, L-1)
            Hi = H[:, :, 1:]
            pwi = pw_s[bidx, ci]                                                 # (B, U, L-1, S)
            if Wc is None:
                p = (pwi / self.Nt).to(o.c) if o.torch else (pwi / self.Nt).astype(o.c)
                R = R + xp.einsum("buls,bulsrt,bulsqt->busrq", p, Hi, xp.conj(Hi))
            else:
                w = Wc[bidx, ci]                                                 # (B, U, L-1, S, Nt)
                z = xp.einsum("bulsrt,bulst->bulsr", Hi, w)
                amp = pwi * act_s[bidx, ci]
                amp = amp.to(o.c) if o.torch else amp.astype(o.c)
                R = R + xp.einsum("buls,bulsr,bulsq->busrq", amp, z, xp.conj(z))
        a_s = act_s * pw_s / self.p_cell[:, :, None]                            # relative power
        res = xp.einsum("buc,bcs->bus", self.rx_res, a_s)
        white = res + self.n_ue[:, :, None]
        eye = o.arr(np.eye(Nr), "c")
        R = R + white[..., None, None] * eye
        H0 = H[:, :, 0]
        v = _dominant_right(o, H0)
        g = xp.einsum("busrt,bust->busr", H0, v)
        p0 = self.p_cell[bidx[..., 0], self.serving][:, :, None]
        csi = p0 * _quad_inv(o, R, g)
        return R, v, csi

    # ------------------------------------------------------------------ #
    def run(self) -> BatchedResult:
        import time
        t_setup = time.perf_counter()
        self._setup()
        o, xp = self.o, self.o.xp
        B, U, C, K, S, spr = self.B, self.U, self.C, self.K, self.S, self.spr
        Nt, T = self.Nt, int(self.n_slots)
        P = self.harq_rtt + 4                                                   # HARQ processes per user
        a = o.arr
        rng = self.rng
        bidx = a(np.arange(B), "i")
        bB = bidx[:, None]
        uidx = a(np.arange(U), "i")
        n_mcs = self.ab.n_mcs
        # state
        avg = o.full((B, U), 1.0)
        last = o.full((B, U), -1.0)
        olla = o.zeros((B, U))
        delivered = o.zeros((B, U))
        served = o.zeros((B, U))
        first_tx = o.zeros((B, U))
        first_nack = o.zeros((B, U))
        rbg_used = o.zeros((B, C))
        prb_used = o.zeros((B, C))
        slot_bits = o.zeros((B, T))
        mcs_hist = o.zeros((B, n_mcs))
        h_act = o.zeros((B, U, P), "b")
        h_due = o.zeros((B, U, P), "i")
        h_first = o.zeros((B, U, P), "i")
        h_mcs = o.zeros((B, U, P), "i")
        h_tbs = o.zeros((B, U, P))
        h_nrbg = o.zeros((B, U, P), "i")
        h_ntx = o.zeros((B, U, P), "i")
        h_nprb = o.zeros((B, U, P), "i")
        h_acc = o.zeros((B, U, P, S))
        beta = 1.0 / float(self.pf_window)
        act_u = None if self.active is None else a(np.broadcast_to(np.asarray(self.active, bool), (B, U)).copy(), "b")
        pf_a, pf_b = dict(pf=(1.0, 1.0), mr=(1.0, 0.0), rr=(0.0, 0.0))[_sched_key(self.scheduler)]
        rbg_prb_f = a(self.sims[0].rbg_prb)
        rec = {k: [] for k in ("mcs", "eff_db", "ack", "bits", "scheduled", "n_prb", "grid")} if self.record else None
        # initial CSI, all cells transmitting
        H = self.ch.at(0.0)
        ones_s = o.full((B, C, S), 1.0)
        pw_full = self.p_cell[:, :, None] * ones_s
        _, v0, csi0 = self._phy(H, ones_s, None, pw_full)
        hist = [(10 * xp.log10(o.clip(csi0, 1e-30, None)), v0)]
        o.sync()
        t0 = time.perf_counter()
        t_setup = t0 - t_setup
        for n in range(T):
            t = n * self.slot_s
            csi_db, csi_v = hist[0]
            rb_db = csi_db.reshape(B, U, K, spr).mean(-1)                         # (B, U, K)
            owner = o.full((B, C, K), -1, "i")
            owner_p = o.full((B, C, K), -1, "i")
            # ---- retransmissions first (oldest first, one per user and slot) ----
            due = h_act & (h_due <= n)
            if bool(o.any(due.reshape(-1), 0)):
                key = xp.where(due, h_first, o.full(due.shape, 1 << 40, "i"))
                p_sel = o.argmax(-key, -1)                                        # (B, U) earliest due process
                has = o.any(due, -1)
                k_sel = o.gather(key, p_sel[..., None], -1)[..., 0]
                pending = has.clone() if o.torch else has.copy()
                while bool(o.any(pending.reshape(-1), 0)):
                    # per cell the pending user with the oldest TB
                    big = o.full((B, C, U), 1 << 41, "i")
                    kk = xp.where(self.member & pending[:, None, :], k_sel[:, None, :], big)
                    usel = o.argmax(-kk, -1)                                       # (B, C)
                    valid = o.gather(kk, usel[..., None], -1)[..., 0] < (1 << 41)
                    if not bool(o.any(valid.reshape(-1), 0)):
                        break
                    psel = o.gather(p_sel, usel, 1)                                # (B, C)
                    need = h_nrbg[bB, usel, psel]
                    free = owner < 0
                    nfree = free.sum(-1)
                    ok = valid & (nfree >= need)
                    # best free RBGs by CSI (no outer-loop offset)
                    q = o.gather(rb_db, usel[..., None].expand(B, C, K) if o.torch else
                                 np.broadcast_to(usel[..., None], (B, C, K)), 1)
                    q = xp.where(free, q, o.full(q.shape, -1e30))
                    order = o.argsort(q, -1, descending=True)
                    rank = o.argsort(order, -1)
                    take = ok[..., None] & (rank < need[..., None])
                    owner = xp.where(take, usel[..., None] + 0 * owner, owner)
                    owner_p = xp.where(take, psel[..., None] + 0 * owner_p, owner_p)
                    # delayed: due next slot
                    late = valid & ~ok
                    bl, cl = o.nz(late)
                    if len(bl):
                        h_due[bl, usel[bl, cl], psel[bl, cl]] = n + 1
                    bv, cv = o.nz(valid)
                    pending[bv, usel[bv, cv]] = False
            # ---- new transmissions: scheduler per RBG ----
            free_p = ~h_act                                                       # (B, U, P)
            can = o.any(free_p, -1)                                               # a free HARQ process
            if act_u is not None:
                can = can & act_u
            rate = self._rate_est(rb_db + olla[..., None])                         # (B, U, K)
            if pf_a == 0.0:                                                       # round robin: longest wait
                prio = -(last * (U + 1) + uidx)                                   # smaller last, then user
                metric = xp.where(rate > 0, prio[..., None] + 0 * rate, o.full(rate.shape, -np.inf))
            else:
                avg_pf = avg.sum(0)[None] + 0 * avg if self.carriers else avg
                metric = rate ** pf_a / o.clip(avg_pf, 1e-9, None)[..., None] ** pf_b
                metric = xp.where(rate > 0, metric, o.full(rate.shape, -np.inf))
            metric = xp.where(can[..., None], metric, o.full(metric.shape, -np.inf))
            mc = xp.where(self.member[..., None], metric[:, None], o.full((B, C, U, K), -np.inf))
            best = o.argmax(mc, 2)                                                # (B, C, K)
            bval = o.gather(mc, best[:, :, None], 2)[:, :, 0]
            newk = (owner < 0) & xp.isfinite(bval)
            owner = xp.where(newk, best, owner)
            # per user: RBGs of its new TB (in its serving cell)
            srvK = self.serving[..., None].expand(B, U, K) if o.torch else np.broadcast_to(
                self.serving[..., None], (B, U, K))
            own_u = o.gather(owner, srvK, 1)                                      # (B, U, K) owner of the user's cell RBGs
            new_u = o.gather(newk, srvK, 1) & (own_u == uidx[None, :, None])       # (B, U, K)
            got_new = o.any(new_u, -1)
            p_new = o.argmax(o.i_(free_p), -1)                                     # first free process
            pcell = o.gather(p_new, o.clip(owner, 0, None).reshape(B, C * K), 1).reshape(B, C, K)
            owner_p = xp.where(newk, pcell, owner_p)
            # link adaptation of the new TBs
            nprb_new = (o.i_(new_u) * self.rbg_prb).sum(-1)                        # (B, U)
            m_s = new_u[..., self.rbg_of]                                          # (B, U, S)
            mcs_new, tbs_new = self.ab.select(10 ** (csi_db / 10), m_s, o.clip(nprb_new, 1, None), olla)
            ok_new = got_new & (tbs_new > 0)
            # open the new processes
            bu = o.nz(ok_new)
            pb = p_new[bu]
            h_nprb[bu[0], bu[1], pb] = nprb_new[bu]
            h_act[bu[0], bu[1], pb] = True
            h_first[bu[0], bu[1], pb] = n
            h_mcs[bu[0], bu[1], pb] = mcs_new[bu]
            h_tbs[bu[0], bu[1], pb] = tbs_new[bu]
            h_nrbg[bu[0], bu[1], pb] = new_u.sum(-1)[bu]
            h_ntx[bu[0], bu[1], pb] = 0
            h_acc[bu[0], bu[1], pb] = 0.0
            # ---- power control ----
            act = owner >= 0                                                      # (B, C, K)
            pw = self.p_cell[:, :, None] * o.f_(act)                               # (B, C, K)
            if self.power_control == "fair":
                pw = self._fair_power(owner, csi_db, act)
            act_s = act[..., self.rbg_of]
            pw_s = pw[..., self.rbg_of]
            used = o.f_(act)
            rbg_used = rbg_used + used.mean(-1)
            prb_used = prb_used + (used * rbg_prb_f).sum(-1) / self.nprb
            # ---- physical layer ----
            H = self.ch.at(t)
            own_s = owner[..., self.rbg_of]                                        # (B, C, S)
            u_s = o.clip(own_s, 0, None)
            Wc = o.gather(csi_v, u_s[..., None].expand(B, C, S, Nt) if o.torch else
                          np.broadcast_to(u_s[..., None], (B, C, S, Nt)), 1)       # (B, C, S, Nt) users' precoders
            Wc = xp.where(act_s[..., None], Wc, 0 * Wc)
            R, v, csi = self._phy(H, act_s, Wc, pw_s)
            if self.csi_full:
                _, v, csi = self._phy(H, o.full((B, C, S), 1.0), None, self.p_cell[:, :, None] * o.full((B, C, S), 1.0))
            # data SINR of every user on its own cell's samples with that cell's precoder there
            srvS = self.serving[..., None].expand(B, U, S) if o.torch else np.broadcast_to(
                self.serving[..., None], (B, U, S))
            w_u = o.gather(Wc, srvS[..., None].expand(B, U, S, Nt) if o.torch else
                           np.broadcast_to(srvS[..., None], (B, U, S, Nt)), 1)
            g = xp.einsum("busrt,bust->busr", H[:, :, 0], w_u)
            p_u = o.gather(pw_s, srvS, 1)                                          # (B, U, S)
            sinr = p_u * _quad_inv(o, R, g)                                       # (B, U, S)
            own_us = o.gather(own_s, srvS, 1)                                      # (B, U, S)
            proc_us = o.gather(owner_p[..., self.rbg_of], srvS, 1)
            mine = own_us == uidx[None, :, None]
            hist.append((10 * xp.log10(o.clip(csi, 1e-30, None)), v))
            if len(hist) > max(self.csi_delay, 1):
                hist.pop(0)
            # ---- decoding per HARQ process used this slot ----
            got = o.zeros((B, U))
            eff_rec = o.full((B, U), float("nan"))
            ack_rec = o.full((B, U), -1.0)
            mcs_rec = o.full((B, U), -1.0)
            u01 = a(rng.random((B, U, 2)))
            used_p = o.zeros((B, U, P), "b")
            for j in range(2):
                # j = 0: the process with the lowest id used this slot, j = 1: another one
                pm = xp.where(mine & ~o.gather(used_p, o.clip(proc_us, 0, None), 2),
                              proc_us, o.full(proc_us.shape, P, "i"))
                pj = pm.min(-1).values if o.torch else pm.min(-1)                 # (B, U)
                has = pj < P
                if not bool(o.any(has.reshape(-1), 0)):
                    break
                pjc = o.clip(pj, 0, P - 1)
                m = mine & (proc_us == pj[..., None])                              # (B, U, S)
                # chase combining: add this transmission's samples in allocation order
                pos = o.cumsum(o.i_(m), -1) - 1
                pos = o.clip(pos, 0, S - 1)
                acc = h_acc[bB, uidx[None, :], pjc]                                # (B, U, S)
                add = o.zeros((B, U, S))
                val = xp.where(m, sinr, 0 * sinr)
                if o.torch:
                    add.scatter_add_(2, pos, val)
                else:
                    np.add.at(add, (np.arange(B)[:, None, None], np.arange(U)[None, :, None], pos), val)
                acc = acc + add
                nrbg = h_nrbg[bB, uidx[None, :], pjc]
                cnt = nrbg * spr
                mask = a(np.arange(S), "i")[None, None, :] < cnt[..., None]
                mcs = h_mcs[bB, uidx[None, :], pjc]
                nprb = o.clip(h_nprb[bB, uidx[None, :], pjc], 1, self.nprb)
                eff = o.zeros((B, U))
                qm = self.ab.qm_t[mcs]
                for qq in self.ab.qms:
                    e = self.ab.eff_db(acc, mask, qq)
                    eff = xp.where(qm == qq, e, eff)
                p_err = self.ab.bler(eff, mcs, nprb)
                ack = u01[..., j] >= p_err
                ntx = h_ntx[bB, uidx[None, :], pjc] + 1
                first = has & (ntx == 1)
                firstf = o.f_(first)
                first_tx = first_tx + firstf
                first_nack = first_nack + firstf * (~ack)
                upd = first & (ack | (mcs > 0))
                step = xp.where(ack, self.olla_up + 0 * olla, -self.olla_dn + 0 * olla)
                olla = o.clip(xp.where(upd, olla + step, olla), self.olla_lo, self.olla_hi)
                served = served + firstf
                last = xp.where(first, n + 0 * last, last)
                if o.torch:
                    mcs_hist.index_put_((bB.expand(B, U)[first], mcs[first]), o.t.ones_like(mcs[first], dtype=o.f),
                                        accumulate=True)
                else:
                    np.add.at(mcs_hist, (np.broadcast_to(np.arange(B)[:, None], (B, U))[first], mcs[first]), 1.0)
                tbs = h_tbs[bB, uidx[None, :], pjc]
                okb = has & ack
                got = got + xp.where(okb, tbs, 0 * tbs)
                done = has & (ack | (ntx >= self.harq_max_tx))
                again = has & ~done
                bu = o.nz(has)
                pp = pjc[bu]
                h_acc[bu[0], bu[1], pp] = acc[bu]
                h_ntx[bu[0], bu[1], pp] = ntx[bu]
                h_act[bu[0], bu[1], pp] = ~done[bu]
                h_due[bu[0], bu[1], pp] = xp.where(again[bu], n + self.harq_rtt + 0 * pp, h_due[bu[0], bu[1], pp])
                used_p[bu[0], bu[1], pp] = True
                if self.record and j == 0:
                    eff_rec = xp.where(has, eff, eff_rec)
                    ack_rec = xp.where(has, o.f_(ack), ack_rec)
                    mcs_rec = xp.where(has, o.f_(mcs), mcs_rec)
            delivered = delivered + got
            slot_bits[:, n] = got.sum(-1)
            avg = (1 - beta) * avg + beta * got
            if self.record:
                rec["mcs"].append(o.np(mcs_rec))
                rec["eff_db"].append(o.np(eff_rec))
                rec["ack"].append(o.np(ack_rec))
                rec["bits"].append(o.np(got))
                rec["scheduled"].append(o.np(o.any(mine, -1)))
                rec["n_prb"].append(o.np((o.i_(mine[..., ::spr]) * self.rbg_prb).sum(-1)))
                rec["grid"].append(o.np(owner))
        o.sync()
        t_loop = time.perf_counter() - t0
        cfg = dict(backend=o.name, device=str(o.dev) if o.dev is not None else "cpu", precision=self.precision,
                   drops=B, users=U, n_cells=C, n_rbg=K, samples=S, n_links=self.L, Nr=self.Nr, Nt=Nt,
                   scheduler=_sched_key(self.scheduler), power_control=self.power_control,
                   harq_max_tx=self.harq_max_tx, harq_rtt=self.harq_rtt, csi_delay=self.csi_delay,
                   n_prb=self.nprb, scs=self.sims[0].scs_, full_buffer=True,
                   bandwidth_hz=float(self.lbs[0].network.cells[0].bandwidth))
        trace = {k: np.stack(v) for k, v in rec.items()} if self.record else {}
        timing = dict(setup_s=t_setup, loop_s=t_loop, slot_ms=1e3 * t_loop / max(T, 1),
                      user_slots_per_s=B * U * T / max(t_loop, 1e-12))
        return BatchedResult(T, self.slot_s, self.serving_np.copy(), o.np(delivered), o.np(served), o.np(first_tx),
                             o.np(first_nack), o.np(olla), o.np(rbg_used) / T, o.np(prb_used) / T, o.np(slot_bits),
                             o.np(mcs_hist), cfg, trace, timing)

    # ------------------------------------------------------------------ #
    def _fair_power(self, owner, csi_db, act):
        """Per cell and slot: the power of the cell's active PRBs, split among
        its scheduled users by :func:`fair_power_allocation` (gain per unit
        power: the user's CSI SINR at the nominal power, averaged over its
        RBGs). Returns the power per PRB of every RBG (B, C, K)."""
        o, xp = self.o, self.o.xp
        B, C, K = owner.shape
        U = self.U
        own = xp.where(act, owner, o.full(owner.shape, U, "i"))
        onehot = o.f_(own[..., None] == o.arr(np.arange(U), "i"))             # (B, C, K, U)
        n_res = xp.einsum("bcku,k->bcu", onehot, self.rbg_prb_f)               # PRBs per user
        g = 10 ** (csi_db.reshape(B, U, K, self.spr).mean(-1) / 10)            # (B, U, K)
        p_nom = o.gather(self.p_cell, self.serving, 1)                          # (B, U)
        gm = (g.mean(-1) / p_nom)[:, None, :] + 0 * n_res                      # (B, C, U)
        budget = (self.p_cell * (o.f_(act) * self.rbg_prb_f).sum(-1))         # (B, C)
        p = fair_power_allocation(gm, n_res, budget, alpha=self.fairness, xp=xp)
        return xp.einsum("bcku,bcu->bck", onehot, p)


class _NoChannel:
    """Stand-in channel for runs driven by given slot channels: the reference
    setup only needs its links and single-ray coefficients."""

    def __init__(self, lb):
        U, C = lb.coupling_db.shape
        self.lb = lb
        self.links = [np.arange(C) for _ in range(U)]

    def user_coefficients(self, u):
        C = self.lb.coupling_db.shape[1]
        return [(np.full((1, 1, 1), 10 ** (self.lb.coupling_db[u, c] / 20) + 0j), np.zeros(1), np.zeros(1))
                for c in range(C)]


def _sched_key(s) -> str:
    k = str(s).lower().replace("_", "-")
    if k in ("pf", "proportional-fair"):
        return "pf"
    if k in ("rr", "round-robin"):
        return "rr"
    if k in ("max-rate", "maxrate", "mr", "max-c/i"):
        return "mr"
    raise ValueError(f"unknown scheduler {s!r} (pf, rr, max-rate)")


# --------------------------------------------------------------------------- #
# differentiable pieces
# --------------------------------------------------------------------------- #

def fair_power_allocation(gain, n_res, budget, alpha: float = 1.0, iters: int = 40, xp=None):
    """Alpha-fair downlink power allocation.

    Maximises sum_u U_alpha(r_u) over the users of each cell with
    r_u = n_u log2(1 + p_u g_u) (``n_u = n_res`` resources at power ``p_u``
    each, ``g_u = gain`` SINR per unit power) subject to sum_u n_u p_u <=
    ``budget``; U_alpha = log for alpha = 1, r^(1-alpha)/(1-alpha)
    otherwise (alpha = 0: water-filling, maximum sum rate; large alpha:
    max-min fairness). ``gain``, ``n_res`` (..., U), ``budget`` (...,);
    users with ``n_res = 0`` get no power. The KKT condition of each user,
    U'(r_u) n_u g_u / ((1 + p_u g_u) ln 2) = mu n_u, is solved for p_u by
    bisection for a given multiplier mu, and mu by an outer bisection on
    the budget (``iters`` steps each); works on NumPy and PyTorch tensors
    of any batch shape. Returns p (..., U), power per resource."""
    if xp is None:
        try:
            import torch
            xp = torch if isinstance(gain, torch.Tensor) else np
        except ImportError:                                                   # pragma: no cover
            xp = np
    tor = xp is not np
    clamp = (lambda a, lo=None, hi=None: xp.clamp(a, lo, hi)) if tor else np.clip
    g = clamp(gain, 1e-30, None)
    n = n_res
    on = n > 0
    Pb = budget[..., None]

    def dU(r):
        r = clamp(r, 1e-12, None)
        return r ** (-alpha) if alpha != 0 else 0 * r + 1.0

    def p_of(mu):
        # largest p with marginal utility >= mu: f(p) = dU(r(p)) g / ((1+pg) ln2) decreasing in p
        lo = 0 * g
        hi = 0 * g + Pb / clamp(n, 1.0, None)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            r = n * xp.log2(1 + mid * g)
            f = dU(r) * g / ((1 + mid * g) * math.log(2))
            up = f > mu
            lo = xp.where(up, mid, lo)
            hi = xp.where(up, hi, mid)
        return xp.where(on, 0.5 * (lo + hi), 0 * g)

    # bracket mu: small mu spends everything, large mu nothing
    big = 0 * Pb + 1e30
    lo_m = 0 * Pb + 1e-30
    hi_m = big
    for _ in range(iters):
        mid = xp.sqrt(lo_m * hi_m)
        spend = (n * p_of(mid)).sum(-1, keepdims=True) if not tor else (n * p_of(mid)).sum(-1, keepdim=True)
        over = spend > Pb
        lo_m = xp.where(over, mid, lo_m)
        hi_m = xp.where(over, hi_m, mid)
    p = p_of(hi_m)
    spend = (n * p).sum(-1, keepdims=True) if not tor else (n * p).sum(-1, keepdim=True)
    p = p * xp.where(spend > 0, Pb / clamp(spend, 1e-300, None), 0 * spend)    # use the whole budget
    return xp.where(on, p, 0 * p)


def expected_goodput(sinr, mask=None, n_prb=None, abstraction: MIESMAbstraction | None = None,
                     temperature: float | None = None):
    """Expected delivered bits of one transmission per row of ``sinr``
    (..., N) (linear, per sample; ``mask`` marks the samples of the
    allocation, ``n_prb`` its PRBs, default N), maximised over the MCS table:
    max_m TBS_m (1 - BLER_m). PyTorch tensors keep their gradient (through
    the MIESM mapping and the BLER curve of the best MCS); ``temperature``
    (bits) replaces the max by a soft maximum (log-sum-exp), smooth across
    MCS switches. NumPy input gives NumPy output."""
    try:
        import torch
        tor = isinstance(sinr, torch.Tensor)
    except ImportError:                                                       # pragma: no cover
        tor = False
    ab = abstraction or MIESMAbstraction()
    if tor:
        o = _Ops("torch", sinr.device, "double" if sinr.dtype == torch.float64 else "single")
    else:
        o = _Ops("numpy")
        sinr = np.asarray(sinr, float)
    N = sinr.shape[-1]
    n_prb = int(n_prb or N)
    key = ("_eg", n_prb, o.name, str(o.dev), str(o.f))
    cache = ab.__dict__.setdefault("_batched_cache", {})
    if key not in cache:
        cache[key] = _Abstraction(ab, n_prb, 0.1, o)
    A = cache[key]
    m = mask if mask is not None else (o.full(sinr.shape, True, "b"))
    np_ = o.full(sinr.shape[:-1], n_prb, "i")
    outs = []
    for j in range(A.n_mcs):
        e = A.eff_db(sinr, m, int(A.qm[j]))
        mcs = o.full(e.shape, j, "i")
        b = A.bler(e, mcs, np_)
        outs.append(A.tbs[n_prb, j] * (1 - b))
    G = o.xp.stack(outs, -1)
    if temperature:
        if tor:
            return temperature * torch.logsumexp(G / temperature, -1)
        return temperature * np.log(np.exp((G - G.max(-1, keepdims=True)) / temperature).sum(-1)) + G.max(-1)
    return G.max(-1).values if tor else G.max(-1)


def network_utility(H, power, serving, noise, n_prb: int = 1, alpha: float = 1.0, precoding: str = "mrt",
                    abstraction=None, temperature: float | None = 50.0):
    """Differentiable full-load network utility.

    ``H`` (U, C, S, Nr, Nt) complex channels of every user to every cell at
    ``S`` frequency samples, ``power`` (C,) transmit power per sample (linear,
    any unit consistent with ``noise``), ``serving`` (U,) cell indices,
    ``noise`` per sample. Each cell sends to its user with maximum-ratio
    precoding on the strongest eigenmode (``precoding="mrt"``) and every
    other cell interferes with the average power of its antennas (all cells
    loaded); the receiver is MMSE-IRC. Returns (utility, rate (U,)) with the
    rate the expected goodput per slot (:func:`expected_goodput`, users of a
    cell sharing it equally) and the utility sum log(rate) (alpha = 1) or the
    alpha-fair sum. Works with gradients when ``H`` or ``power`` are PyTorch
    tensors with ``requires_grad``."""
    import torch
    U, C, S, Nr, Nt = H.shape
    p = power
    srv = torch.as_tensor(serving, dtype=torch.long, device=H.device)
    Hs = H[torch.arange(U), srv]                                               # (U, S, Nr, Nt)
    # interference covariance: other cells, isotropic precoding over their antennas
    Hc = H * torch.sqrt(p / Nt)[None, :, None, None, None]
    R = torch.einsum("ucsrt,ucsqt->ucsrq", Hc, Hc.conj())
    mask = torch.ones(U, C, dtype=R.real.dtype, device=H.device)
    mask[torch.arange(U), srv] = 0
    R = (R * mask[:, :, None, None, None]).sum(1)
    R = R + noise * torch.eye(Nr, dtype=R.dtype, device=H.device)
    # serving: dominant right singular vector (eigen-beamforming)
    A = torch.einsum("usrt,usrq->ustq", Hs.conj(), Hs)
    _, V = torch.linalg.eigh(A)
    v = V[..., -1]
    g = torch.einsum("usrt,ust->usr", Hs, v) * torch.sqrt(p[srv])[:, None, None]
    x = torch.linalg.solve(R, g[..., None])[..., 0]
    sinr = torch.real((g.conj() * x).sum(-1))                                  # (U, S)
    gp = expected_goodput(sinr, n_prb=n_prb, abstraction=abstraction, temperature=temperature)
    share = torch.zeros(C, dtype=gp.dtype, device=H.device).index_add_(0, srv, torch.ones_like(gp))
    rate = gp / share[srv]
    if alpha == 1:
        util = torch.log(torch.clamp(rate, 1e-9)).sum()
    else:
        util = (torch.clamp(rate, 1e-9) ** (1 - alpha) / (1 - alpha)).sum()
    return util, rate


def coverage_utility(gain, power, noise, n_prb: int = 51, alpha: float = 1.0, abstraction=None,
                     temperature: float | None = 50.0, load: float = 1.0):
    """Differentiable network utility from local-average gains.

    ``gain`` (U, S) linear path gain of every user to every site (path powers
    summed without phases, so the value is smooth in positions: no
    small-scale fading), ``power`` (S,) and ``noise`` in the same units.
    Users attach to the strongest site; SINR = p_s g_us / (load sum_other p g
    + noise); each user's rate is the expected goodput of ``n_prb`` PRBs at
    that SINR (:func:`expected_goodput`) shared equally among the users of
    its site. Returns (utility, rate (U,) bits per slot, serving (U,))."""
    import torch
    U, S = gain.shape
    rx = gain * power[None]
    srv = torch.argmax(rx.detach(), 1)
    s_ = rx[torch.arange(U), srv]
    i_ = rx.sum(1) - s_
    sinr = s_ / (load * i_ + noise)
    gp = expected_goodput(sinr[:, None].expand(U, 4), n_prb=n_prb, abstraction=abstraction,
                          temperature=temperature)
    share = torch.zeros(S, dtype=gp.dtype, device=gain.device).index_add_(0, srv, torch.ones_like(gp))
    rate = gp / share[srv]
    if alpha == 1:
        util = torch.log(torch.clamp(rate, 1e-9)).sum()
    else:
        util = (torch.clamp(rate, 1e-9) ** (1 - alpha) / (1 - alpha)).sum()
    return util, rate, srv


@dataclass
class SiteOptimization:
    """Result of :func:`optimize_sites`: positions (steps + 1, S, 3),
    utility, mean and 5th percentile user rate (Mbit/s) per step, the final
    rate per user (bit/s), serving sites, and the coverage share (SINR above
    -5 dB) per step."""
    positions: np.ndarray
    utility: np.ndarray
    mean_rate: np.ndarray
    p5_rate: np.ndarray
    rate: np.ndarray
    serving: np.ndarray
    coverage: np.ndarray


def optimize_sites(tracer, sites, users, fc: float, power_dbm=30.0, bandwidth: float = 20e6, scs: float = 30e3,
                   steps: int = 20, max_step: float = 16.0, min_step: float = 0.5, noise_figure_db: float = 7.0,
                   bounds=None, alpha: float = 1.0) -> SiteOptimization:
    """Move base stations to raise a network utility, by gradient ascent
    through the ray tracer (:class:`propagon.difftrace.DiffTracer`).

    ``sites`` (S, 3) start positions (isotropic, ``power_dbm`` each),
    ``users`` (U, 3). Each step traces every site to every user (the path set
    follows the current positions), takes the local-average gains (path
    powers), attaches users to their strongest site and evaluates
    :func:`coverage_utility` (sum of log expected rates, every site loaded).
    The gradient with respect to the horizontal site positions gives each
    site's direction;
    a backtracking line search tries steps of ``max_step`` metres, then half
    as far, down to ``min_step``, and takes the first that raises the
    utility. Paths appear and disappear as sites move, so the utility jumps
    on the scale of a few metres: the gradient gives the trend, the line
    search keeps only real gains. Stops early when no step helps. Moves into a
    building or out of ``bounds`` ((x0, x1), (y0, y1)) are clipped or undone
    per site."""
    import torch

    from ..difftrace import DiffTracer
    from .budget import thermal_noise_dbm
    dt = DiffTracer(tracer, fc, dtype=torch.float64)
    sites = np.atleast_2d(np.asarray(sites, float)).copy()
    users = torch.as_tensor(np.atleast_2d(np.asarray(users, float)), dtype=torch.float64)
    S = len(sites)
    z = sites[:, 2].copy()
    zt = torch.as_tensor(z, dtype=torch.float64)
    n_prb = max(1, int(bandwidth * 0.9 // (12 * scs)))
    p_mw = torch.as_tensor(np.broadcast_to(10 ** (np.asarray(power_dbm, float) / 10), (S,)).copy(),
                           dtype=torch.float64)
    noise = float(10 ** (thermal_noise_dbm(bandwidth, noise_figure_db) / 10))
    scene = tracer.scene

    def evaluate(xy):
        G = torch.stack([dt.trace(torch.cat([xy[s], zt[s:s + 1]]), users).gain() for s in range(S)], 1)
        return coverage_utility(G, p_mw, noise, n_prb=n_prb, alpha=alpha)

    def legal(xy_new, xy_old):
        x = xy_new.clone()
        if bounds is not None:
            x[:, 0].clamp_(*bounds[0])
            x[:, 1].clamp_(*bounds[1])
        if scene is not None and scene.n_triangles:
            bad = scene.inside(np.c_[x.numpy(), z]) >= 0
            if bad.any():
                x[torch.as_tensor(bad)] = xy_old[torch.as_tensor(bad)]
        return x

    hist = dict(p=[], u=[], m=[], p5=[], cov=[])

    def log(xy, util, rate):
        r = rate.detach().numpy() / 0.5e-3 / 1e6
        hist["p"].append(np.c_[xy.detach().numpy(), z])
        hist["u"].append(float(util.detach()))
        hist["m"].append(float(r.mean()))
        hist["p5"].append(float(np.percentile(r, 5)))
        hist["cov"].append(float(np.mean(r > 0)))

    xy = torch.tensor(sites[:, :2], dtype=torch.float64, requires_grad=True)
    util, rate, srv = evaluate(xy)
    log(xy, util, rate)
    for _ in range(steps):
        g, = torch.autograd.grad(util, xy)
        n = torch.linalg.norm(g, dim=1)
        if float(n.max()) <= 0:
            break
        d = g / torch.clamp(n, 1e-30)[:, None]                                 # every site moves h metres
        h = float(max_step)
        moved = False
        base = xy.detach()
        while h >= min_step:
            with torch.no_grad():
                cand = legal(base + h * d, base)
            c = cand.clone().requires_grad_(True)
            u2, r2, s2 = evaluate(c)
            if float(u2.detach()) > float(util.detach()):
                xy, util, rate, srv, moved = c, u2, r2, s2, True
                break
            h *= 0.5
        if not moved:
            break
        log(xy, util, rate)
    return SiteOptimization(np.array(hist["p"]), np.array(hist["u"]), np.array(hist["m"]), np.array(hist["p5"]),
                            rate.detach().numpy() / 0.5e-3, srv.numpy(), np.array(hist["cov"]))
