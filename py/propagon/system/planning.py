"""Network planning: neighbours, PCIs, frequencies and capacity on a map.

System 3.2, part 2. The planning tasks an operator runs before and after a
network goes on air, on any :class:`~propagon.system.LinkBudget` (stochastic
TR 38.901, measured, or ray-traced with
:func:`~propagon.system.rtnet.rt_link_budget`):

* :func:`neighbour_relations`: the neighbour list of every cell, as automatic
  neighbour relations would build it from the users' measurement reports (a
  cell is a neighbour when it comes within a handover margin of the serving
  cell for enough users);
* :func:`plan_pci`: physical cell identities, PCI = 3 N_ID(1) + N_ID(2) with
  N_ID(1) in 0..335 and N_ID(2) in 0..2 (TS 38.211 Clause 7.4.2.1), free of
  collisions (two neighbours with one PCI) and confusions (two neighbours of
  one cell with one PCI), with the sectors of a site sharing N_ID(1) and the
  PSS index N_ID(2) chosen to minimize mod-3 conflicts between strong
  neighbours; :func:`pci_conflicts` counts all three for any plan;
* :func:`plan_frequencies`: one of ``n`` channels per cell, chosen to
  minimize the co-channel interference the users see (greedy start and local
  search on the interference graph of the link budget), returning a network
  whose cells carry the new centre frequencies, so that every SINR and
  simulation of Propagon System uses the plan;
* :func:`capacity_plan`: picks base-station sites from a list of candidates
  (on a real map: every candidate traced once) until a target share of the
  users gets a target rate, adding at each step the site that serves the
  most unserved demand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .budget import LinkBudget, _db

__all__ = ["neighbour_relations", "Neighbours", "plan_pci", "pci_conflicts", "PCIPlan", "plan_frequencies",
           "FrequencyPlan", "capacity_plan", "CapacityPlan", "subset_sinr", "user_rates"]


# --------------------------------------------------------------------------- #
# Neighbour relations
# --------------------------------------------------------------------------- #
@dataclass
class Neighbours:
    """``counts[i, j]``: users served by cell i that see cell j within
    ``margin_db`` of their serving cell; ``strength[i, j]`` the share of
    cell i's users that do; ``adjacency`` the symmetric neighbour relation."""
    counts: np.ndarray
    strength: np.ndarray
    adjacency: np.ndarray
    margin_db: float
    lists: list = field(default_factory=list)

    def summary(self) -> dict:
        deg = self.adjacency.sum(1)
        return dict(cells=int(len(deg)), relations=int(self.adjacency.sum() // 2),
                    mean_neighbours=float(deg.mean()), max_neighbours=int(deg.max()))


def neighbour_relations(lb: LinkBudget, margin_db: float = 6.0, min_share: float = 0.02,
                        min_users: int = 1, max_neighbours: int | None = 32) -> Neighbours:
    """Neighbour relations from the users' received powers: cell j is a
    neighbour of cell i when at least ``min_users`` and ``min_share`` of
    cell i's users receive cell j within ``margin_db`` of cell i (the
    handover candidates of an A3 event). Relations are made symmetric. At
    most ``max_neighbours`` per cell (the strongest)."""
    rx = lb.rx_dbm
    U, C = rx.shape
    srv = lb.serving
    d = rx[np.arange(U), srv][:, None] - rx                         # (U, C) margin to each cell
    near = (d <= margin_db) & (np.arange(C)[None] != srv[:, None])
    counts = np.zeros((C, C), int)
    np.add.at(counts, (np.repeat(srv, C), np.tile(np.arange(C), U)), near.ravel().astype(int))
    per = np.bincount(srv, minlength=C).astype(float)
    share = counts / np.maximum(per[:, None], 1.0)
    adj = (counts >= min_users) & (share >= min_share)
    if max_neighbours is not None:
        for i in range(C):
            idx = np.flatnonzero(adj[i])
            if len(idx) > max_neighbours:
                keep = idx[np.argsort(-share[i, idx])[:max_neighbours]]
                adj[i] = False
                adj[i, keep] = True
    adj = adj | adj.T
    np.fill_diagonal(adj, False)
    st = np.maximum(share, share.T)
    return Neighbours(counts, st, adj, float(margin_db), [list(np.flatnonzero(a)) for a in adj])


# --------------------------------------------------------------------------- #
# PCI planning
# --------------------------------------------------------------------------- #
@dataclass
class PCIPlan:
    pci: np.ndarray
    conflicts: dict
    random_conflicts: dict | None = None
    info: dict = field(default_factory=dict)


def pci_conflicts(pci, nb: Neighbours, site=None) -> dict:
    """Collisions (neighbours with the same PCI), confusions (pairs of
    neighbours of one cell with the same PCI), mod-3 conflicts (neighbours with
    the same PSS index N_ID(2) = PCI mod 3) and their strength-weighted sum
    (the share of users that see both)."""
    pci = np.asarray(pci)
    A = nb.adjacency
    iu = np.triu_indices(len(pci), 1)
    nbr = A[iu]
    same = pci[iu[0]] == pci[iu[1]]
    m3 = (pci[iu[0]] % 3) == (pci[iu[1]] % 3)
    if site is not None:
        site = np.asarray(site)
        co = site[iu[0]] == site[iu[1]]
    else:
        co = np.zeros_like(nbr)
    coll = int((nbr & same).sum())
    conf = 0
    for i in range(len(pci)):
        p = pci[nb.lists[i]]
        if len(p) > 1:
            _, c = np.unique(p, return_counts=True)
            conf += int((c * (c - 1) // 2).sum())
    mod3 = int((nbr & m3 & ~same).sum())
    w = float((nb.strength[iu] * (nbr & m3)).sum())
    return dict(collisions=coll, confusions=conf, mod3=mod3, mod3_weight=round(w, 4),
                mod3_cosite=int((co & m3).sum()))


def plan_pci(nb: Neighbours, site, azimuth=None, n_group: int = 336, seed: int | None = 0,
             iters: int = 2000) -> PCIPlan:
    """PCIs for every cell. Each site gets one N_ID(1) group (0..335) by greedy
    colouring of the site graph that joins sites with neighbouring cells or a
    common neighbour (distance-2 colouring, so neither collisions nor
    confusions are possible while groups last); the sectors of a site get the
    three PSS indices N_ID(2), and a local search over the 3! rotations per
    site minimizes the strength-weighted mod-3 conflicts with neighbours.
    ``site``: site index of every cell; ``azimuth``: sector azimuths (sorts the
    sectors of a site, default cell order). Also scores a random plan."""
    rng = np.random.default_rng(seed)
    site = np.asarray(site, int)
    C = len(site)
    sites = np.unique(site)
    S = len(sites)
    sidx = {s: k for k, s in enumerate(sites)}
    cell_site = np.array([sidx[s] for s in site])
    A = nb.adjacency
    A2 = A | ((A.astype(int) @ A.astype(int)) > 0)                    # neighbours or common neighbour
    np.fill_diagonal(A2, False)
    G = np.zeros((S, S), bool)
    ii, jj = np.nonzero(A2)
    G[cell_site[ii], cell_site[jj]] = True
    np.fill_diagonal(G, False)
    # DSATUR greedy colouring of the site graph
    color = -np.ones(S, int)
    deg = G.sum(1)
    for _ in range(S):
        sat = np.array([len({color[j] for j in np.flatnonzero(G[i]) if color[j] >= 0}) if color[i] < 0 else -1
                        for i in range(S)])
        cand = np.flatnonzero(sat == sat.max())
        i = cand[np.argmax(deg[cand])]
        used = {color[j] for j in np.flatnonzero(G[i]) if color[j] >= 0}
        c = 0
        while c in used:
            c += 1
        color[i] = c % n_group
    order = [np.flatnonzero(cell_site == k) for k in range(S)]
    if azimuth is not None:
        az = np.asarray(azimuth, float)
        order = [o[np.argsort(az[o])] for o in order]
    import itertools
    perms = list(itertools.permutations(range(3)))
    rot = rng.integers(0, len(perms), S)

    def assign(rot):
        pci = np.zeros(C, int)
        for k, cells in enumerate(order):
            p = perms[rot[k]]
            for m, c in enumerate(cells):
                pci[c] = 3 * color[k] + p[m % 3]
        return pci

    W = nb.strength * A

    def cost(pci):
        m = (pci[:, None] % 3) == (pci[None] % 3)
        return float((W * m).sum() / 2)

    best = assign(rot)
    bc = cost(best)
    for _ in range(int(iters)):
        k = int(rng.integers(S))
        r = rot.copy()
        r[k] = int(rng.integers(len(perms)))
        p = assign(r)
        c = cost(p)
        if c <= bc:
            rot, best, bc = r, p, c
    rand = rng.integers(0, 3 * n_group, C)
    return PCIPlan(best, pci_conflicts(best, nb, site), pci_conflicts(rand, nb, site),
                   dict(groups_used=int(color.max() + 1), sites=S))


# --------------------------------------------------------------------------- #
# Frequency planning
# --------------------------------------------------------------------------- #
@dataclass
class FrequencyPlan:
    channel: np.ndarray
    network: object
    objective: float
    history: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


def _with_channels(net, channel, spacing_hz):
    out = net.copy()
    for c, k in zip(out.cells, channel):
        c.fc = float(c.fc + int(k) * spacing_hz)
    return out


def plan_frequencies(lb: LinkBudget, n_channels: int = 3, spacing_hz: float | None = None,
                     objective: str = "sum_log", iters: int = 20, seed: int | None = 0,
                     fixed: dict | None = None, anneal_steps: int = 20000) -> FrequencyPlan:
    """One of ``n_channels`` adjacent channels (``spacing_hz``, default the
    cell bandwidth) per cell. Objective ``"sum_log"``: maximize the sum over
    users of log2(SINR) of the large-scale SINR (proportional fairness), or
    ``"interference"``: minimize the total interference-to-signal ratio.
    Greedy start (cells in order of their users' load take the channel with
    least interference), simulated annealing over single-cell moves
    (``anneal_steps``), then rounds of single-cell moves until no move helps
    (at most ``iters`` rounds). ``fixed``: {cell: channel} kept.
    Returns the channels, the network with the new centre frequencies and
    the objective after each round."""
    rng = np.random.default_rng(seed)
    net = lb.network
    C = net.n_cells
    U = lb.n_ues
    spacing = float(spacing_hz or net.cells[0].bandwidth)
    rx = 10 ** (lb.rx_dbm / 10)
    srv = lb.serving
    s = rx[np.arange(U), srv]
    n = 10 ** (lb.noise_dbm / 10)
    fixed = dict(fixed or {})
    base = np.array([c.fc for c in net.cells])

    def score(ch):
        f = base + ch * spacing
        co = np.isclose(f[srv][:, None], f[None, :], rtol=1e-9)
        i = (rx * co).sum(1) - s
        if objective == "interference":
            return -float((i / s).sum())
        return float(np.log2(s / (i + n)).sum())

    ch = np.zeros(C, int)
    load = np.bincount(srv, minlength=C)
    order = np.argsort(-load)
    assigned = np.zeros(C, bool)
    for c in order:
        if c in fixed:
            ch[c] = fixed[c]
            assigned[c] = True
            continue
        best, bv = 0, -np.inf
        for k in range(n_channels):
            ch[c] = k
            # interference among assigned cells and c only
            m = assigned.copy()
            m[c] = True
            f = base + ch * spacing
            users = np.flatnonzero(m[srv])
            co = np.isclose(f[srv[users]][:, None], f[None, :], rtol=1e-9) & m[None]
            i = (rx[users] * co).sum(1) - s[users]
            v = float(np.log2(s[users] / (i + n[users])).sum())
            if v > bv:
                best, bv = k, v
        ch[c] = best
        assigned[c] = True
    hist = [score(ch)]
    # simulated annealing over single-cell moves, then a greedy polish
    free = np.array([c for c in range(C) if c not in fixed], int)
    site = net.site_of_cell
    groups = [g for g in (np.flatnonzero(site == k) for k in np.unique(site))
              if len(g) > 1 and not any(int(c) in fixed for c in g)]
    cur, cv = ch.copy(), hist[0]
    best, bv = ch.copy(), hist[0]
    n_sa = int(anneal_steps)
    t0 = 3.0 * max(abs(cv), 1.0) / max(U, 1)
    for k in range(n_sa):
        T = t0 * 1e-3 ** (k / max(n_sa, 1))
        prev = cur.copy()
        if rng.random() < 0.5 and len(groups):
            g = groups[int(rng.integers(len(groups)))]                # permute the channels of one site
            cur[g] = (cur[g] + 1 + rng.integers(n_channels - 1)) % n_channels if rng.random() < 0.5 \
                else rng.permutation(cur[g])
        else:
            c = int(free[rng.integers(len(free))])
            cur[c] = (cur[c] + 1 + rng.integers(n_channels - 1)) % n_channels
        v = score(cur)
        if v >= cv or rng.random() < math.exp((v - cv) / T):
            cv = v
            if v > bv:
                best, bv = cur.copy(), v
        else:
            cur = prev
    ch = best
    hist.append(bv)
    for _ in range(int(iters)):
        improved = False
        for c in rng.permutation(free):
            cur_k = ch[c]
            bv, bk = hist[-1], cur_k
            for k in range(n_channels):
                if k == cur_k:
                    continue
                ch[c] = k
                v = score(ch)
                if v > bv + 1e-9:
                    bv, bk = v, k
            ch[c] = bk
            if bk != cur_k:
                hist.append(bv)
                improved = True
        if not improved:
            break
    return FrequencyPlan(ch, _with_channels(net, ch, spacing), hist[-1], hist,
                         dict(n_channels=int(n_channels), spacing_hz=spacing, objective=objective))


# --------------------------------------------------------------------------- #
# Capacity planning
# --------------------------------------------------------------------------- #
def subset_sinr(lb: LinkBudget, active, load=1.0):
    """Serving cell (strongest active) and downlink SINR (dB) of every user
    when only the cells in ``active`` (bool (C,)) transmit, co-channel, each
    interferer at ``load`` (scalar or per cell) of its power."""
    act = np.asarray(active, float)
    rx = 10 ** (lb.rx_dbm / 10) * act[None]
    srv = np.argmax(rx, 1)
    ld = np.broadcast_to(np.asarray(load, float), (rx.shape[1],))
    s = rx[np.arange(len(srv)), srv]
    i = (rx * ld[None]).sum(1) - s * ld[srv]
    sinr = _db(s / (i + 10 ** (lb.noise_dbm / 10)))
    return srv, sinr


def user_rates(lb: LinkBudget, active, demand_bps=None, sinr_min_db: float = -6.0, overhead: float = 0.25,
               abstraction=None, n_prb: int = 10, iters: int = 30):
    """Downlink user rates (bit/s) with only ``active`` cells on air. The
    full-cell rate of a user is the cell bandwidth times the spectral
    efficiency of the highest MCS whose 10 % BLER threshold its SINR meets
    (``abstraction``, default MIESM) times 1 - ``overhead``. Without
    ``demand_bps`` the cell's time is shared equally (round robin, full
    load). With it the load-coupling model of planning tools is solved by
    fixed-point iteration: a cell's load is the time its users need for their
    demands, sum d_u / R_u (at most 1), every interferer transmits that share
    of the time, and the users of a cell with load above 1 get R_u / load_c
    of their demand's share. Users below ``sinr_min_db`` get 0. Returns
    (rates, serving cell, SINR dB, cell loads)."""
    from .abstraction import MIESMAbstraction
    ab = abstraction or MIESMAbstraction()
    thr = ab.thresholds_db(n_prb)
    se = np.array([m.qm * m.rate for m in ab.mcs])
    C = lb.network.n_cells
    bw = np.array([c.bandwidth for c in lb.network.cells])
    act = np.asarray(active, bool)

    def full_rates(load):
        srv, sinr = subset_sinr(lb, act, load)
        k = np.searchsorted(thr, sinr, side="right") - 1
        eff = np.where((k >= 0) & (sinr >= sinr_min_db), se[np.clip(k, 0, len(se) - 1)], 0.0)
        return srv, sinr, bw[srv] * eff * (1 - overhead)

    if demand_bps is None:
        srv, sinr, R = full_rates(1.0)
        ok = R > 0
        n = np.bincount(srv[ok], minlength=C)
        return np.where(ok, R / np.maximum(n[srv], 1), 0.0), srv, sinr, act.astype(float)
    d = np.broadcast_to(np.asarray(demand_bps, float), (lb.n_ues,))
    load = act.astype(float)
    for _ in range(int(iters)):
        srv, sinr, R = full_rates(load)
        need = np.where(R > 0, d / np.maximum(R, 1e-9), 0.0)
        raw = np.bincount(srv, weights=need, minlength=C)
        new = np.minimum(raw, 1.0) * act
        if np.max(np.abs(new - load)) < 1e-4:
            load = new
            break
        load = 0.5 * load + 0.5 * new
    srv, sinr, R = full_rates(load)
    need = np.where(R > 0, d / np.maximum(R, 1e-9), 0.0)
    raw = np.bincount(srv, weights=need, minlength=C)
    rate = np.where(R > 0, d / np.maximum(raw[srv], 1.0), 0.0)
    return rate, srv, sinr, load


@dataclass
class CapacityPlan:
    sites: list
    satisfied: list
    covered: list
    mean_rate_mbps: list
    p5_rate_mbps: list
    active: np.ndarray
    info: dict = field(default_factory=dict)


def capacity_plan(lb: LinkBudget, demand_mbps=5.0, target: float = 0.95, sinr_min_db: float = -6.0,
                  max_sites: int | None = None, start=(), overhead: float = 0.25) -> CapacityPlan:
    """Greedy site selection on a link budget that holds every candidate
    site (its cells): starting from ``start`` sites, add each step the
    candidate site that most raises the demand served in the load-coupling
    model (:func:`user_rates`, the sum over users of min(rate, demand) with
    ``demand_mbps`` scalar or per user), until ``target`` of the users get
    their demand, ``max_sites`` are chosen or no site serves more. Returns the chosen sites in order and the satisfied share,
    coverage (SINR above ``sinr_min_db``), mean and 5th percentile rate after
    each step."""
    net = lb.network
    site = net.site_of_cell
    cand = list(np.unique(site))
    dem = np.broadcast_to(np.asarray(demand_mbps, float) * 1e6, (lb.n_ues,))
    chosen = list(start)
    active = np.isin(site, chosen)
    sat, cov, mr, p5 = [], [], [], []
    max_sites = len(cand) if max_sites is None else int(max_sites)

    def evaluate(act):
        if not act.any():
            return 0.0, 0.0, np.zeros(lb.n_ues)
        r, _, s, _ = user_rates(lb, act, dem, sinr_min_db, overhead)
        return float((r >= dem * (1 - 1e-6)).mean()), float((s >= sinr_min_db).mean()), r

    def served(r):
        return float(np.minimum(r, dem).sum() / dem.sum())

    srv_share = []
    while len(chosen) < max_sites:
        best, bsrv = None, -1.0
        for s in cand:
            if s in chosen:
                continue
            a = active | (site == s)
            v, c, r = evaluate(a)
            sv = served(r)
            if sv > bsrv + 1e-12:
                best, bsrv = s, sv
        if best is None or (srv_share and bsrv <= srv_share[-1] + 1e-9):
            break                                                       # no site serves more demand
        chosen.append(int(best))
        active = active | (site == best)
        v, c, r = evaluate(active)
        sat.append(v)
        cov.append(c)
        srv_share.append(served(r))
        mr.append(float(r.mean() / 1e6))
        p5.append(float(np.percentile(r, 5) / 1e6))
        if v >= target:
            break
    return CapacityPlan(chosen, sat, cov, mr, p5, active,
                        dict(served_share=srv_share, candidates=len(cand), demand_mbps=float(np.mean(dem) / 1e6), target=target))
