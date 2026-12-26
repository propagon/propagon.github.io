"""Edge computing: offloading tasks from users to servers at the base stations.

System 3.2, part 5. A user with a computing task (``bits`` of input,
``cycles`` of work) runs it on its own processor or sends it over the uplink
to a multi-access edge computing (MEC) server at its cell's site, which runs
it and sends back a small result. The models are those of the MEC surveys
(Mao, You, Zhang, Huang and Letaief, IEEE Commun. Surveys Tuts. 19(4), 2017):

* local: time cycles / f_local, energy kappa f_local^2 cycles;
* offloaded: uplink time bits / R_ul (energy p_tx bits / R_ul), backhaul
  delay, queueing and service at the server (cycles / f_server), downlink of
  the result.

Here the uplink rates come from the network: :func:`uplink_rates` gives each
user's rate from its link budget (its uplink SINR with power control, the
MIESM thresholds of the link abstraction, the cell's bandwidth shared by the
users that offload). :func:`plan_offloading` lets every user choose local or
edge to minimize its mean latency (or energy) given the others' choices, a
best-response iteration with the M/M/1 delays of the servers and uplinks.
:func:`simulate_offloading` then runs the tasks one by one (Poisson
arrivals, exponential work, first-come first-served queues by the Lindley
recursion) and returns per-task latency and energy; with exponential
service the server delays match the M/M/1 sojourn time 1 / (mu - lambda),
which :func:`mm1_sojourn` gives for the check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .abstraction import MIESMAbstraction
from .budget import LinkBudget, thermal_noise_dbm

__all__ = ["Tasks", "uplink_rates", "plan_offloading", "OffloadPlan", "simulate_offloading", "OffloadResult",
           "mm1_sojourn"]


@dataclass
class Tasks:
    """Task model: Poisson arrivals of ``rate_hz`` per user, ``bits`` of input
    (mean), ``cycles_per_bit`` of work (exponential), ``result_bits`` back;
    device CPU ``f_local_hz`` with ``kappa`` (energy kappa f^2 per cycle),
    transmit power ``p_tx_w``; server ``f_server_hz`` per site and
    ``backhaul_ms`` between the cell and the server. ``independent_work``:
    the work of a task is exponential with mean bits x cycles_per_bit on its
    own, instead of proportional to its input size."""
    rate_hz: float = 2.0
    bits: float = 2e5
    cycles_per_bit: float = 1000.0
    result_bits: float = 1e4
    f_local_hz: float = 1e9
    kappa: float = 1e-27
    p_tx_w: float = 0.2
    f_server_hz: float = 20e9
    backhaul_ms: float = 2.0
    independent_work: bool = False

    @property
    def cycles(self) -> float:
        return self.bits * self.cycles_per_bit


def mm1_sojourn(arrival_hz, service_hz):
    """Mean time in an M/M/1 queue, 1 / (mu - lambda) (inf when unstable)."""
    lam, mu = np.asarray(arrival_hz, float), np.asarray(service_hz, float)
    return np.where(lam < mu, 1.0 / np.maximum(mu - lam, 1e-300), np.inf)


def _uplink_table(lb: LinkBudget, p_max_dbm: float = 23.0, p0_dbm: float = -90.0, alpha: float = 0.8,
                  ul_share: float = 0.3, overhead: float = 0.25, n_prb: int | None = None,
                  interference_margin_db: float = 3.0, abstraction=None):
    """Rate (bit/s) and SINR (dB) of every user with at most 1, 2, ... n PRBs, both (U, n), and the cells' PRBs."""
    ab = abstraction or MIESMAbstraction()
    net = lb.network
    U = lb.n_ues
    srv = lb.serving
    cl = lb.coupling_db[np.arange(U), srv]                           # coupling (negative dB)
    pl = -cl
    cells = net.cells
    bw = np.array([cells[c].bandwidth for c in srv])
    scs = 30e3
    n_tot = np.maximum(1, (0.9 * bw // (12 * scs)).astype(int))
    n = np.arange(1, int(n_tot.max(initial=1)) + 1)
    p_prb = np.minimum(p_max_dbm - 10 * np.log10(n), (p0_dbm + 10 * np.log10(2.0) + alpha * pl)[:, None])   # 30 kHz
    nf = np.array([cells[c].noise_figure_db for c in srv])
    noise = np.array([thermal_noise_dbm(12 * scs, f) for f in nf]) + interference_margin_db
    sinr = p_prb + (cl - noise)[:, None]
    se = np.array([m.qm * m.rate for m in ab.mcs])
    eff = np.zeros((U, len(n)))
    for j, m in enumerate(n):
        k = np.searchsorted(ab.thresholds_db(int(m)), sinr[:, j], side="right") - 1
        eff[:, j] = np.where(k >= 0, se[np.clip(k, 0, len(se) - 1)], 0.0)
    # bits per RE x resource elements per second of the n PRBs (12 n subcarriers x scs symbols/s)
    rate = eff * n * 12 * scs * ul_share * (1 - overhead)
    if n_prb is None:                                                  # the best number of PRBs up to n
        best = np.array([np.maximum.accumulate(np.where(r > np.r_[-1.0, np.maximum.accumulate(r)[:-1]], n - 1, 0))
                         for r in rate]).reshape(U, len(n))
    else:
        best = np.broadcast_to(np.minimum(n, int(n_prb)) - 1, (U, len(n)))
    u = np.arange(U)[:, None]
    return rate[u, best], sinr[u, best], n_tot


def _shared(table, n_users):
    """The column of :func:`_uplink_table` for ``n_users`` equal shares of the band."""
    rate, sinr, n_tot = table
    n_users = np.maximum(n_users, 1)
    c = np.maximum(n_tot // n_users, 1) - 1
    u = np.arange(len(c))
    return rate[u, c] * np.minimum(1.0, n_tot / n_users), sinr[u, c]


def uplink_rates(lb: LinkBudget, offloading=None, p_max_dbm: float = 23.0, p0_dbm: float = -90.0,
                 alpha: float = 0.8, ul_share: float = 0.3, overhead: float = 0.25, n_prb: int | None = None,
                 interference_margin_db: float = 3.0, abstraction=None):
    """Uplink rate (bit/s) and SINR (dB) of every user to its serving cell if
    it is alone there: fractional power control per PRB min(P_max - 10 log10
    n, P0 + 10 log10 2^mu + alpha PL) on n PRBs (TS 38.213 Clause 7.1.1 form,
    as in the System uplink), SINR from the coupling with the cell's noise and
    an ``interference_margin_db`` rise, the spectral efficiency of the highest
    MCS meeting 10 % BLER, times the bandwidth of the n PRBs, the uplink share
    ``ul_share`` (TDD) and 1 - ``overhead``. Every user gets the number of
    PRBs with its highest rate: all of them near the base station, few of them
    at the cell edge, where the power does not reach further. ``n_prb`` sets
    the number instead. With ``offloading`` (bool per user) the PRBs of each
    cell are divided equally among its offloading users."""
    table = _uplink_table(lb, p_max_dbm, p0_dbm, alpha, ul_share, overhead, n_prb, interference_margin_db, abstraction)
    n_users = np.ones(lb.n_ues, int)
    if offloading is not None:
        n_users = np.bincount(lb.serving[np.asarray(offloading, bool)], minlength=lb.network.n_cells)[lb.serving]
    return _shared(table, n_users)


@dataclass
class OffloadPlan:
    offload: np.ndarray
    latency_s: np.ndarray
    rounds: int
    info: dict = field(default_factory=dict)


def _mean_latency(off, tasks, table, srv, site, n_sites, objective, r_dl=None):
    lam = tasks.rate_hz
    U = len(off)
    n_cell = np.bincount(srv[off], minlength=int(srv.max()) + 1)
    r_ul = _shared(table, n_cell[srv])[0]
    # uplink of one user: M/M/1 with exponential task sizes (service rate r / bits)
    mu_ul = r_ul / tasks.bits
    t_ul = mm1_sojourn(lam, mu_ul)
    # server: all offloaded tasks of the site
    load = np.bincount(site[srv][off], minlength=n_sites) * lam
    mu_s = tasks.f_server_hz / tasks.cycles
    t_srv = mm1_sojourn(load[site[srv]], mu_s)
    t_dl = tasks.result_bits / np.maximum(r_dl if r_dl is not None else 10 * table[0][:, -1], 1e-9)
    t_edge = t_ul + 2 * tasks.backhaul_ms * 1e-3 + t_srv + t_dl
    t_loc = mm1_sojourn(lam, tasks.f_local_hz / tasks.cycles) * np.ones(U)
    if objective == "energy":
        e_edge = tasks.p_tx_w * tasks.bits / np.maximum(r_ul, 1e-9)
        e_loc = tasks.kappa * tasks.f_local_hz ** 2 * tasks.cycles * np.ones(U)
        return t_edge, t_loc, e_edge, e_loc
    return t_edge, t_loc, None, None


def plan_offloading(lb: LinkBudget, tasks: Tasks, objective: str = "latency", max_rounds: int = 50,
                    deadline_s: float | None = None, seed: int | None = 0, **ul_kw) -> OffloadPlan:
    """Best-response offloading: starting with every task local, users in
    random order switch to the edge (or back) when that lowers their mean
    latency (``objective="latency"``) or their energy while the mean latency
    stays within ``deadline_s`` (``"energy"``), given the others' choices
    (M/M/1 uplinks shared in the cell and an M/M/1 server per site), until no
    user wants to switch. Converges because the shared delays only grow
    with the number of offloading users (a congestion game)."""
    rng = np.random.default_rng(seed)
    U = lb.n_ues
    srv = lb.serving
    site = lb.network.site_of_cell
    n_sites = int(site.max()) + 1
    table = _uplink_table(lb, **ul_kw)
    off = np.zeros(U, bool)
    rounds = 0

    def cost(u, choice):
        off[u] = choice
        te, tl, ee, el = _mean_latency(off, tasks, table, srv, site, n_sites, objective)
        t = te[u] if choice else tl[u]
        if objective == "energy":
            e = ee[u] if choice else el[u]
            return (0 if deadline_s is None or t <= deadline_s else 1, e, t)
        return (t,)

    for rounds in range(1, max_rounds + 1):
        changed = False
        for u in rng.permutation(U):
            cur = bool(off[u])
            c_cur, c_alt = cost(u, cur), cost(u, not cur)
            new = (not cur) if c_alt < c_cur else cur
            off[u] = new
            changed |= new != cur
        if not changed:
            break
    te, tl, _, _ = _mean_latency(off, tasks, table, srv, site, n_sites, "latency")
    lat = np.where(off, te, tl)
    return OffloadPlan(off.copy(), lat, rounds, dict(offload_share=float(off.mean()), objective=objective))


@dataclass
class OffloadResult:
    latency_s: np.ndarray
    energy_j: np.ndarray
    user: np.ndarray
    edge: np.ndarray
    server_sojourn_s: np.ndarray
    info: dict = field(default_factory=dict)

    def summary(self) -> dict:
        lat = self.latency_s * 1e3
        out = dict(tasks=int(len(lat)), edge_share=round(float(self.edge.mean()), 3),
                   mean_ms=round(float(lat.mean()), 2), p95_ms=round(float(np.percentile(lat, 95)), 2),
                   energy_mj=round(float(self.energy_j.mean() * 1e3), 3))
        if self.edge.any():
            out["server_ms"] = round(float(self.server_sojourn_s.mean() * 1e3), 2)
        out.update(self.info)
        return out


def _lindley(arr, serv):
    """FCFS single-server departure times for sorted arrivals and services."""
    dep = np.empty_like(arr)
    t = -np.inf
    for i, (a, s) in enumerate(zip(arr, serv)):
        t = max(t, a) + s
        dep[i] = t
    return dep


def simulate_offloading(lb: LinkBudget, tasks: Tasks, offload, duration_s: float = 60.0,
                        seed: int | None = 0, **ul_kw) -> OffloadResult:
    """Task-by-task simulation of an offloading decision ``offload`` (bool per
    user, or "local" / "edge", where "edge" offloads every user whose uplink
    rate is above zero): Poisson arrivals per user, exponential
    input size and work, FCFS queues for every device CPU, every user's
    share of the uplink and every site's server."""
    rng = np.random.default_rng(seed)
    U = lb.n_ues
    srv = lb.serving
    site = lb.network.site_of_cell[srv]
    if isinstance(offload, str):                                       # "edge": every user with an uplink
        offload = np.full(U, offload == "edge") & (uplink_rates(lb, **ul_kw)[0] > 0)
    off = np.asarray(offload, bool)
    r_ul, _ = uplink_rates(lb, offloading=off, **ul_kw)
    lat, en, who, edge, srv_t = [None] * U, [None] * U, [None] * U, [None] * U, [None] * U
    # arrivals and sizes
    A, B, Cy = [], [], []
    for u in range(U):
        n = rng.poisson(tasks.rate_hz * duration_s)
        a = np.sort(rng.uniform(0, duration_s, n))
        b = rng.exponential(tasks.bits, n)
        A.append(a)
        B.append(b)
        Cy.append(rng.exponential(tasks.cycles, n) if tasks.independent_work else b * tasks.cycles_per_bit)
    ready = {}
    for u in range(U):
        if not off[u]:
            dep = _lindley(A[u], Cy[u] / tasks.f_local_hz)
            lat[u] = dep - A[u]
            en[u] = tasks.kappa * tasks.f_local_hz ** 2 * Cy[u]
            edge[u] = np.zeros(len(dep), bool)
            srv_t[u] = np.zeros(len(dep))
        else:
            t_ul = B[u] / max(r_ul[u], 1e-9)
            dep = _lindley(A[u], t_ul)
            ready[u] = dep + tasks.backhaul_ms * 1e-3
            en[u] = tasks.p_tx_w * t_ul
            edge[u] = np.ones(len(dep), bool)
        who[u] = np.full(len(A[u]), u)
    # servers
    for s in np.unique(site):
        users = [u for u in ready if site[u] == s]
        if not users:
            continue
        arr = np.concatenate([ready[u] for u in users])
        cyc = np.concatenate([Cy[u] for u in users])
        owner = np.concatenate([np.full(len(ready[u]), u) for u in users])
        idx = np.argsort(arr, kind="stable")
        dep = np.empty_like(arr)
        dep[idx] = _lindley(arr[idx], cyc[idx] / tasks.f_server_hz)
        for u in users:
            m = owner == u
            t_dl = tasks.result_bits / max(10 * r_ul[u], 1e-9)
            done = dep[m] + tasks.backhaul_ms * 1e-3 + t_dl
            lat[u] = done - A[u]
            srv_t[u] = dep[m] - arr[m]
    return OffloadResult(np.concatenate(lat), np.concatenate(en), np.concatenate(who), np.concatenate(edge),
                         np.concatenate(srv_t), dict(duration_s=duration_s, users=U, offloading=int(off.sum())))
