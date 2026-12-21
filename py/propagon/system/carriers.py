"""Carrier aggregation and dual connectivity.

System 3.2, part 3. Users served on more than one carrier at once:

* :func:`carrier_aggregation`: one network on several component carriers
  (co-located cells, for example 3.5 GHz and 2.1 GHz on every sector), the
  same users on all of them. Each carrier has its own HARQ, link adaptation
  and channel (path loss and fading at its own frequency; the LOS states and
  shadowing of a site are shared because the geometry is). The scheduler is
  joint: the proportional-fair metric of a user on every carrier divides by
  its throughput over all carriers (``joint=True``; ``False`` gives
  independent schedulers per carrier, as without cross-carrier
  scheduling). ``ca_share`` of the users are CA-capable; the others stay on
  their primary carrier. Runs the batched loop of System 3.1 with the
  carriers as the batch, so carriers need the same number of PRBs.
* :func:`dual_connectivity`: users connected to a master cell group (a
  macro layer) and a secondary cell group (a small-cell layer on another
  carrier) with independent schedulers in each node, compared with the
  master layer alone and with the best single layer; and
  :func:`split_bearer`, the per-file throughput of a split bearer whose
  traffic is divided between the two legs, where the secondary leg is
  reached over an X2/Xn link with ``backhaul_ms`` of delay: the split that
  finishes a file soonest is found per user.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .batched import BatchedSimulation
from .budget import link_budget
from .network import Network, UEs

__all__ = ["carrier_networks", "carrier_aggregation", "CAResult", "dual_connectivity", "DCResult",
           "split_bearer"]


def carrier_networks(net: Network, carriers) -> list:
    """Copies of ``net`` on each carrier: ``carriers`` is a list of dicts
    with ``fc`` and optionally ``bandwidth``, ``power_dbm`` and ``scenario``
    for every cell."""
    out = []
    for car in carriers:
        n = net.copy()
        for c in n.cells:
            c.fc = float(car["fc"])
            if "bandwidth" in car:
                c.bandwidth = float(car["bandwidth"])
            if "power_dbm" in car:
                c.power_dbm = float(car["power_dbm"])
            if "scenario" in car:
                c.scenario = car["scenario"]
        out.append(n)
    return out


@dataclass
class CAResult:
    """Per user throughput (bit/s) on every carrier (``per_carrier`` (K, U))
    and in total; ``capable`` the CA-capable users."""
    per_carrier: np.ndarray
    capable: np.ndarray
    duration_s: float
    serving: np.ndarray
    raw: object = None
    info: dict = field(default_factory=dict)

    @property
    def throughput_bps(self) -> np.ndarray:
        return self.per_carrier.sum(0)

    def summary(self) -> dict:
        tp = self.throughput_bps / 1e6
        C = int(self.serving.max() + 1)
        out = dict(users=int(len(tp)), carriers=int(len(self.per_carrier)), mean=round(float(tp.mean()), 3),
                   p5=round(float(np.percentile(tp, 5)), 3), p50=round(float(np.median(tp)), 3),
                   cell=round(float(tp.sum() / C), 3),
                   per_carrier_cell=[round(float(x.sum() / 1e6 / C), 3) for x in self.per_carrier])
        for name, m in (("ca_users", self.capable), ("legacy_users", ~self.capable)):
            if m.any():
                out[name] = dict(n=int(m.sum()), mean=round(float(tp[m].mean()), 3),
                                 p5=round(float(np.percentile(tp[m], 5)), 3))
        return out


def carrier_aggregation(net: Network, ues: UEs, carriers, ca_share: float = 1.0, joint: bool = True,
                        n_slots: int = 200, seed: int | None = 0, backend: str = "numpy",
                        device=None, sim_kw: dict | None = None, lbs=None) -> CAResult:
    """Downlink full-buffer carrier aggregation (see the module docstring).
    ``carriers``: list of dicts for :func:`carrier_networks` (the first is the
    primary carrier, which picks every user's serving cell); ``ca_share``:
    share of CA-capable users (the first ones of a random order); ``lbs``:
    link budgets per carrier, instead of computing them."""
    rng = np.random.default_rng(seed)
    nets = carrier_networks(net, carriers)
    if lbs is None:
        lbs = [link_budget(n, ues, seed=seed) for n in nets]
    srv = lbs[0].serving
    lbs = [lbs[0]] + [dataclasses.replace(lb, serving=srv.copy()) for lb in lbs[1:]]
    U = lbs[0].n_ues
    cap = np.zeros(U, bool)
    cap[rng.permutation(U)[:int(round(ca_share * U))]] = True
    act = np.ones((len(lbs), U), bool)
    act[1:] = cap[None]
    kw = dict(attach="budget")
    kw.update(sim_kw or {})
    r = BatchedSimulation(lbs, n_slots=n_slots, carriers=bool(joint), active=act, backend=backend,
                          device=device, seed=seed, sim_kw=kw).run()
    dur = r.n_slots * r.slot_s
    return CAResult(r.delivered_bits / dur, cap, dur, srv.copy(), r,
                    dict(joint=bool(joint), ca_share=float(ca_share), carriers=[dict(c) for c in carriers],
                         slot_s=r.slot_s))


# --------------------------------------------------------------------------- #
# Dual connectivity
# --------------------------------------------------------------------------- #
@dataclass
class DCResult:
    """Full-buffer user throughput (bit/s) of the master cell group alone
    (``mcg``), the secondary group alone (``scg``), the better single layer
    for each user by SINR (``best_layer``), and dual connectivity (both legs,
    ``dc``)."""
    mcg: np.ndarray
    scg: np.ndarray
    best_layer: np.ndarray
    dc: np.ndarray
    sinr_mcg_db: np.ndarray
    sinr_scg_db: np.ndarray
    info: dict = field(default_factory=dict)

    def summary(self) -> dict:
        def s(x):
            x = x / 1e6
            return dict(mean=round(float(x.mean()), 3), p5=round(float(np.percentile(x, 5)), 3),
                        p50=round(float(np.median(x)), 3))
        return dict(mcg=s(self.mcg), scg=s(self.scg), best_layer=s(self.best_layer), dc=s(self.dc))


def dual_connectivity(mcg_net: Network, scg_net: Network, ues: UEs, n_slots: int = 200,
                      seed: int | None = 0, sim_kw: dict | None = None, backend: str = "numpy") -> DCResult:
    """Dual connectivity of every user to its best cell in ``mcg_net``
    (master node) and in ``scg_net`` (secondary node, another carrier), each
    node with its own proportional-fair scheduler and full buffer. The
    single-layer reference attaches each user to the layer where its SINR is
    higher; its throughput comes from a run with only that layer's users in
    each layer, so the load is shared as it would be."""
    kw = dict(sim_kw or {})
    lb_m = link_budget(mcg_net, ues, seed=seed)
    lb_s = link_budget(scg_net, ues, seed=None if seed is None else seed + 1)
    rm = BatchedSimulation([lb_m], n_slots=n_slots, seed=seed, backend=backend, sim_kw=kw).run()
    rs = BatchedSimulation([lb_s], n_slots=n_slots, seed=seed, backend=backend, sim_kw=kw).run()
    dur_m, dur_s = rm.n_slots * rm.slot_s, rs.n_slots * rs.slot_s
    tm, ts = rm.delivered_bits[0] / dur_m, rs.delivered_bits[0] / dur_s
    sm, ss = lb_m.sinr_db(), lb_s.sinr_db()
    on_s = ss > sm
    # single-layer: each layer only schedules its own users
    am = BatchedSimulation([lb_m], n_slots=n_slots, seed=seed, backend=backend, active=~on_s[None],
                           sim_kw=kw).run()
    as_ = BatchedSimulation([lb_s], n_slots=n_slots, seed=seed, backend=backend, active=on_s[None],
                            sim_kw=kw).run()
    best = np.where(on_s, as_.delivered_bits[0] / dur_s, am.delivered_bits[0] / dur_m)
    return DCResult(tm, ts, best, tm + ts, sm, ss,
                    dict(share_on_scg=float(on_s.mean()), mcg_cells=mcg_net.n_cells, scg_cells=scg_net.n_cells))


def split_bearer(rate_mcg_bps, rate_scg_bps, file_bits: float = 4e6, backhaul_ms: float = 5.0,
                 fixed_split: float | None = None) -> dict:
    """Per-user time to deliver a file of ``file_bits`` over a split bearer:
    a share f on the master leg at ``rate_mcg_bps`` and 1 - f on the
    secondary leg at ``rate_scg_bps`` that starts ``backhaul_ms`` later
    (X2/Xn forwarding). The file is done when both parts are:
        t(f) = max(f S / R_m, d + (1 - f) S / R_s).
    The best f (flow control that knows both rates) is
        f* = (S / R_s + d) / (S / R_m + S / R_s), clipped to [0, 1];
    ``fixed_split`` uses that share instead. Returns the per-user best split,
    time and throughput S / t, and those of the master leg alone."""
    Rm = np.maximum(np.asarray(rate_mcg_bps, float), 1e-9)
    Rs = np.maximum(np.asarray(rate_scg_bps, float), 1e-9)
    S, d = float(file_bits), float(backhaul_ms) * 1e-3
    if fixed_split is None:
        f = np.clip((S / Rs + d) / (S / Rm + S / Rs), 0.0, 1.0)
    else:
        f = np.full_like(Rm, float(fixed_split))
    t = np.maximum(f * S / Rm, np.where(f < 1, d + (1 - f) * S / Rs, 0.0))
    return dict(split=f, time_s=t, throughput_bps=S / t, mcg_only_bps=Rm.copy(),
                gain=(S / t) / Rm)
