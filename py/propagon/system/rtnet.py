"""Ray-traced networks: system-level simulation on ray-traced channels.

System 3.1, part 1. The stochastic TR 38.901 channels of System 1.0 to 3.0
are replaced by Propagon's ray tracer (:class:`propagon.raytrace.RayTracer`):

* :func:`rt_users` places users in a :class:`~propagon.scene.Scene` (on the
  streets, outside buildings) or takes given positions and velocities;
* :func:`rt_link_budget` traces every site of a :class:`Network` (built with
  :meth:`Network.from_sites` or any preset) to every user and returns the
  usual :class:`~propagon.system.budget.LinkBudget`: coupling with the cell's
  antenna pattern and orientation on every path, line of sight, serving cell
  and received powers. The traced paths stay in ``lb.info["rt"]``;
* :class:`RTNetworkChannel` turns those paths into the per-user, per-cell
  MIMO channels the slot-level simulators read (it has the interface of
  :class:`~propagon.system.fading.NetworkChannel`). Each path is one ray with
  its absolute delay, its Doppler shift and its full 2 x 2 polarization
  matrix; the port responses of the BS and UE arrays are applied per path.
  ``SystemSimulation(lb, channel=RTNetworkChannel(lb))`` therefore runs the
  whole System loop (scheduling, HARQ, link adaptation, MMSE-IRC, uplink
  power control) on ray-traced channels, and so does the batched loop of
  :mod:`propagon.system.batched`;
* :func:`rt_trajectory` re-traces moving users along their tracks at a given
  step and gives the channel tensor of every slot (the path set follows the
  users: paths appear and disappear as they would in reality);
* :func:`network_map` gives serving cell, SINR, spectral efficiency and rate
  maps of a whole network on a radio-map surface
  (:mod:`propagon.radiomap`), with the cells' antennas and powers.

Sionna SYS does the same with Sionna RT (channel frequency responses of a
traced scene fed to its scheduler and link adaptation); here the channels feed
the full System simulator and every cell of a multi-site network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from .budget import LinkBudget, thermal_noise_dbm
from .fading import PortPattern
from .network import Network, UEs, require_one_carrier

__all__ = ["rt_users", "rt_link_budget", "RTNetworkChannel", "rt_trajectory", "network_map", "NetworkMap",
           "RTTrajectory", "sample_frequencies"]


# --------------------------------------------------------------------------- #
# users
# --------------------------------------------------------------------------- #

def rt_users(scene=None, n: int = 30, positions=None, area=None, height: float = 1.5, speed_kmh=3.0,
             noise_figure_db: float = 7.0, seed: int | None = 0, min_distance_to=None,
             min_distance: float = 10.0) -> UEs:
    """Outdoor users for a ray-traced network.

    ``positions (U, 3)`` are used as given; otherwise ``n`` users are drawn
    uniformly in ``area`` ((x0, x1), (y0, y1)) (default: the scene's
    bounds) at ``height``, keeping only points outside every building and at
    least ``min_distance`` from the points ``min_distance_to`` (for example
    the sites). ``speed_kmh`` sets :attr:`UEs.speed_kmh` (a value or (U,))."""
    rng = np.random.default_rng(seed)
    if positions is None:
        if area is None:
            if scene is None:
                raise ValueError("give scene, area or positions")
            lo, hi = scene.bounds()
            area = ((lo[0], hi[0]), (lo[1], hi[1]))
        keep = []
        tries = 0
        while sum(len(k) for k in keep) < n and tries < 200:
            m = max(4 * n, 64)
            p = np.c_[rng.uniform(*area[0], m), rng.uniform(*area[1], m), np.full(m, float(height))]
            ok = np.ones(m, bool)
            if scene is not None and scene.n_triangles:
                ok &= scene.inside(p) < 0
            if min_distance_to is not None:
                q = np.atleast_2d(np.asarray(min_distance_to, float))
                ok &= np.min(np.linalg.norm(p[:, None, :2] - q[None, :, :2], axis=-1), 1) >= min_distance
            keep.append(p[ok])
            tries += 1
        positions = np.vstack(keep)[:n]
        if len(positions) < n:
            raise ValueError("could not place enough users outside the buildings")
    positions = np.atleast_2d(np.asarray(positions, float))
    U = len(positions)
    z = np.zeros(U, bool)
    return UEs(positions, z.copy(), z.copy(), z.copy(), np.zeros(U), np.ones(U, int), noise_figure_db, 0.0,
               np.broadcast_to(np.asarray(speed_kmh, float), (U,)).copy())


# --------------------------------------------------------------------------- #
# port responses of the cells on traced paths
# --------------------------------------------------------------------------- #

def _rotations(ori, n):
    from ..antenna import _as_rotation
    R = np.asarray(_as_rotation(ori), float)
    return np.broadcast_to(R, (n, 3, 3)) if R.ndim == 2 else R


class _Ports:
    """Port responses of the cells' arrays (cached port patterns)."""

    def __init__(self, net: Network, bs_antenna=None):
        from ..antenna import AntennaArray
        self.net = net
        self.arrays = {}
        self.patterns = {}
        for c, cell in enumerate(net.cells):
            arr = bs_antenna if bs_antenna is not None else cell.antenna
            arr = AntennaArray(1, 1, "V", "omni", fc=cell.fc) if arr is None else arr.with_fc(cell.fc)
            key = (id(bs_antenna if bs_antenna is not None else cell.antenna), float(cell.fc))
            if key not in self.arrays:
                self.arrays[key] = arr
            self.arrays[c] = self.arrays[key]

    def bs(self, c, dod):
        """(n, ports, 2) responses of cell ``c`` towards departure directions (n, 3)."""
        cell = self.net.cells[c]
        arr = self.arrays[c]
        lam = SPEED_OF_LIGHT / cell.fc
        key = (id(arr), round(lam, 12))
        if key not in self.patterns:
            self.patterns[key] = PortPattern(arr, lam)
        return self.patterns[key].response(dod, _rotations((cell.azimuth, cell.downtilt, 0.0), len(dod)))


# --------------------------------------------------------------------------- #
# link budget
# --------------------------------------------------------------------------- #

def _tracer(scene, tracer, kw):
    from ..raytrace import RayTracer
    if tracer is not None:
        return tracer
    if scene is None:
        raise ValueError("give a scene or a tracer")
    opts = dict(max_depth=2, diffraction=True)
    opts.update(kw)
    return RayTracer(scene, **opts)


def _site_table(net: Network):
    site = net.site_of_cell
    n_s = int(site.max()) + 1
    pos = np.zeros((n_s, 3))
    for c, cell in enumerate(net.cells):
        pos[site[c]] = cell.position
    return pos


def _ue_velocity(ues: UEs, velocity, rng):
    U = len(ues)
    if velocity is not None:
        return np.broadcast_to(np.asarray(velocity, float), (U, 3)).copy()
    v = (ues.speed_kmh if ues.speed_kmh is not None else np.full(U, 3.0)) / 3.6
    a = rng.uniform(0, 2 * np.pi, U)
    return np.c_[v * np.cos(a), v * np.sin(a), np.zeros(U)]


def rt_link_budget(net: Network, ues: UEs, scene=None, tracer=None, ue_antenna=None, ue_orientation=None,
                   velocity=None, association: str = "rsrp", bias_db: dict | None = None, bs_antenna=None,
                   seed: int | None = 0, paths=None, **tracer_kw) -> LinkBudget:
    """Link budget of every user to every cell from traced paths.

    Every distinct site position is traced once to all users
    (:meth:`RayTracer.trace_many`); each sector then weights the paths by its
    own port pattern in its own orientation. ``coupling_db (U, C)`` is the
    power of all paths summed without their phases (the local average, no
    small-scale fading), with the mean gain of the cell's ports and the UE
    array's pattern (summed over its ports and divided by their number) and
    ``ues.antenna_gain_db``; ``pathloss_db`` is the same for isotropic
    antennas (both polarizations collected). Users with no path to a cell get
    -300 dB. ``scene`` or ``tracer`` (default ``RayTracer(scene,
    max_depth=2, diffraction=True, **tracer_kw)``). ``velocity (U, 3)`` m/s
    gives the Doppler shifts (default: ``ues.speed_kmh`` in random horizontal
    directions); ``ue_orientation (U, 3)`` bearing / downtilt / slant
    (default random bearing). ``paths``: already traced paths, one per site
    (skips the tracing). The paths, velocities and orientations are kept in
    ``lb.info["rt"]`` for :class:`RTNetworkChannel`."""
    from ..antenna import AntennaArray
    require_one_carrier(net, "rt_link_budget")
    rng = np.random.default_rng(seed)
    U, C = len(ues), net.n_cells
    fc = float(net.cells[0].fc)
    lam = SPEED_OF_LIGHT / fc
    vel = _ue_velocity(ues, velocity, rng)
    if ue_orientation is None:
        ue_orientation = np.c_[rng.uniform(0, 360, U), np.zeros(U), np.zeros(U)]
    ue_orientation = np.asarray(ue_orientation, float).reshape(U, 3)
    ue_ant = (ue_antenna or AntennaArray(1, 1, "X", "omni", fc=fc)).with_fc(fc)
    ue_pp = PortPattern(ue_ant, lam)
    site_pos = _site_table(net)
    if paths is None:
        rt = _tracer(scene, tracer, tracer_kw)
        paths = rt.trace_many(site_pos, ues.position, fc, rx_velocity=vel)
    if len(paths) != len(site_pos):
        raise ValueError("paths must hold one Paths object per site")
    ports = _Ports(net, bs_antenna)
    site = net.site_of_cell
    coupling = np.full((U, C), -300.0)
    pl = np.full((U, C), 300.0)
    los = np.zeros((U, C), bool)
    # UE responses once per site (they do not depend on the sector)
    ue_resp = []
    for s, p in enumerate(paths):
        v = p.valid
        uu, pp = np.nonzero(v)
        if not len(uu):
            ue_resp.append(None)
            continue
        Rr = np.stack([_rotations(ue_orientation[u], 1)[0] for u in range(U)])[uu]
        a_rx = ue_pp.response(p.doa[uu, pp], Rr)                      # (n, Nr, 2)
        ue_resp.append((uu, pp, a_rx))
        g_iso = np.zeros(U)
        np.add.at(g_iso, uu, (np.abs(p.a[uu, pp, :, 0]) ** 2).sum(-1))  # V-pol tx, both rx pols
        with np.errstate(divide="ignore"):
            pl_s = np.where(g_iso > 0, -10 * np.log10(np.maximum(g_iso, 1e-300)), 300.0)
        los_s = p.los()
        for c in np.flatnonzero(site == s):
            pl[:, c] = pl_s
            los[:, c] = los_s
    for c in range(C):
        r = ue_resp[site[c]]
        if r is None:
            continue
        uu, pp, a_rx = r
        p = paths[site[c]]
        a_tx = ports.bs(c, p.dod[uu, pp])                                 # (n, Nt, 2)
        Cm = np.einsum("rni,rij,rmj->rnm", a_rx, p.a[uu, pp], a_tx)
        pw = (np.abs(Cm) ** 2).sum(1).mean(-1) / a_rx.shape[1]          # mean port, per UE port
        g = np.zeros(U)
        np.add.at(g, uu, pw)
        with np.errstate(divide="ignore"):
            coupling[:, c] = np.where(g > 0, 10 * np.log10(np.maximum(g, 1e-300)), -300.0) + ues.antenna_gain_db
    gain = coupling + pl
    p_tx = np.array([c.power_dbm for c in net.cells])
    bw = np.array([c.bandwidth for c in net.cells])
    rx = coupling + p_tx[None]
    if association == "coupling":
        metric = coupling.copy()
    elif association == "rsrp":
        metric = rx - 10 * np.log10(bw / 15e3)[None]
    else:
        raise ValueError("association must be 'rsrp' or 'coupling'")
    if bias_db:
        metric = metric + np.array([bias_db.get(c.layer, 0.0) for c in net.cells])[None]
    serving = np.argmax(metric, axis=1)
    noise = thermal_noise_dbm(bw[serving], ues.noise_figure_db)
    info = dict(rt=dict(paths=paths, site_positions=site_pos, velocity=vel, ue_orientation=ue_orientation,
                        ue_antenna=ue_ant, ue_pattern=ue_pp, ports=ports),
                bias_db=bias_db or {}, model="ray-traced")
    return LinkBudget(net, ues, coupling, pl, los, gain, np.zeros((U, C, 7)), serving, rx, noise, association, info)


# --------------------------------------------------------------------------- #
# fast-fading channels from the paths
# --------------------------------------------------------------------------- #

@dataclass
class RTNetworkChannel:
    """Per-user MIMO channels to the explicit cells, built from the traced
    paths of :func:`rt_link_budget`.

    Interface of :class:`~propagon.system.fading.NetworkChannel`: ``links``
    (explicit cells per user: every sector of its ``n_sites`` strongest sites,
    the serving site always included), :meth:`user_coefficients` (one ray per
    path: coefficients (P, Nr, Nt) with the carrier phase, absolute delays
    and Doppler shifts), :meth:`response` (channel per resource block at any
    times), :meth:`residual_dbm` and :meth:`wideband_power_db`. The UE array
    and orientations come from the link budget. Over a slot-level run the
    path set is fixed and each path turns with its Doppler shift, which is
    exact while the users move a fraction of a metre; for longer tracks use
    :func:`rt_trajectory`."""

    lb: LinkBudget
    n_sites: int = 3
    scs: float = 30e3
    n_prb: int | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        lb, net = self.lb, self.lb.network
        if "rt" not in lb.info:
            raise ValueError("the link budget has no traced paths (use rt_link_budget)")
        self.rt = lb.info["rt"]
        U = len(lb.ues)
        self.fc = float(net.cells[0].fc)
        self.lam = SPEED_OF_LIGHT / self.fc
        self.ue_antenna = self.rt["ue_antenna"]
        self.ue_orientation = self.rt["ue_orientation"]
        self.velocity = self.rt["velocity"]
        if self.n_prb is None:
            self.n_prb = max(1, int(net.cells[0].bandwidth * 0.9 // (12 * self.scs)))
        k = np.arange(self.n_prb)
        self.f_prb = (k - (self.n_prb - 1) / 2) * 12 * self.scs
        site = net.site_of_cell
        n_s = int(site.max()) + 1
        best = np.full((U, n_s), -np.inf)
        np.maximum.at(best, (np.arange(U)[:, None].repeat(net.n_cells, 1), site[None].repeat(U, 0)),
                      lb.coupling_db)
        order = np.argsort(-best, axis=1)[:, :min(self.n_sites, n_s)]
        srv = site[lb.serving]
        miss = ~(order == srv[:, None]).any(1)
        order[miss, -1] = srv[miss]
        self.sites = order
        self.links = [np.where(np.isin(site, order[u]))[0] for u in range(U)]

    def _coefs(self, u, c):
        p = self.rt["paths"][self.lb.network.site_of_cell[c]]
        v = p.valid[u]
        if not v.any():
            nr = self.rt["ue_pattern"].grid.shape[-2]
            nt = self.rt["ports"].bs(c, np.array([[1.0, 0.0, 0.0]])).shape[1]
            return np.zeros((1, nr, nt), complex), np.zeros(1), np.zeros(1)
        doa, dod, A, tau = p.doa[u, v], p.dod[u, v], p.a[u, v], p.delay[u, v]
        Rr = _rotations(self.ue_orientation[u], len(doa))
        a_rx = self.rt["ue_pattern"].response(doa, Rr)
        a_tx = self.rt["ports"].bs(c, dod)
        Cm = np.einsum("rni,rij,rmj->rnm", a_rx, A, a_tx)
        Cm = Cm * np.exp(-2j * np.pi * self.fc * tau)[:, None, None]
        Cm *= 10 ** (self.lb.ues.antenna_gain_db / 20)
        nu = p.doppler[u, v] if p.doppler is not None else (doa @ self.velocity[u]) / self.lam
        return Cm, tau, nu

    def user_coefficients(self, u):
        """List over ``links[u]`` of (C (P, Nr, Nt), tau (P,), nu (P,))."""
        if u not in self._cache:
            self._cache[u] = [self._coefs(u, int(c)) for c in self.links[u]]
        return self._cache[u]

    def coefficients(self, u, c):
        return self.user_coefficients(u)[list(self.links[u]).index(c)]

    def response(self, t=0.0, users=None, prb=None, freqs=None) -> list:
        """As :meth:`NetworkChannel.response`: per user (L_u, K, Nr, Nt), or
        (T, L_u, K, Nr, Nt) for an array of times."""
        from .fading import _link_response
        users = range(len(self.lb.ues)) if users is None else users
        f = np.atleast_1d(np.asarray(freqs, float)) if freqs is not None else (
            self.f_prb if prb is None else self.f_prb[np.asarray(prb)])
        ts = np.atleast_1d(np.asarray(t, float))
        out = []
        for u in users:
            Hs = [_link_response(C, tau, nu, f, ts, False) for C, tau, nu in self.user_coefficients(u)]
            H = np.stack(Hs, 1)
            out.append(H if np.ndim(t) else H[0])
        return out

    def residual_dbm(self) -> np.ndarray:
        rx = 10 ** (self.lb.rx_dbm / 10)
        tot = rx.sum(1)
        for u, cells in enumerate(self.links):
            tot[u] -= rx[u, cells].sum()
        with np.errstate(divide="ignore"):
            return 10 * np.log10(np.maximum(tot, 0.0))

    def wideband_power_db(self, port: int | None = None, rx_sum: bool = True) -> np.ndarray:
        U, C = self.lb.coupling_db.shape
        out = np.full((U, C), np.nan)
        H = self.response(0.0)
        for u, h in enumerate(H):
            x = np.abs(h) ** 2 if port is None else np.abs(h[..., port:port + 1]) ** 2
            p = x.sum(-1)
            p = p.sum(-1) if rx_sum else p.mean(-1)
            out[u, self.links[u]] = 10 * np.log10(p.mean(-1) + 1e-300)
        return out


# --------------------------------------------------------------------------- #
# moving users: re-traced channel per slot
# --------------------------------------------------------------------------- #

def sample_frequencies(n_prb: int, scs: float = 30e3, samples_per_rbg: int = 2, rbg_config: int = 1) -> np.ndarray:
    """Frequency samples (offsets from the carrier, Hz) at which
    :class:`~propagon.system.SystemSimulation` evaluates the channel:
    ``samples_per_rbg`` per resource-block group of TS 38.214 (``rbg_config``)."""
    from .abstraction import rbg_size
    P = rbg_size(int(n_prb), rbg_config)
    K = int(math.ceil(n_prb / P))
    rbg = np.full(K, P)
    rbg[-1] = n_prb - P * (K - 1)
    x = np.concatenate([k * P + (np.arange(samples_per_rbg) + 0.5) * rbg[k] / samples_per_rbg - 0.5
                        for k in range(K)])
    return (x - (n_prb - 1) / 2) * 12 * scs


@dataclass
class RTTrajectory:
    """Channels of moving users along their tracks.

    ``H (T, U, C, S, Nr, Nt)`` complex64: the channel of every user to every
    cell at ``freqs (S,)`` (offsets from the carrier) in each of ``T`` slots;
    ``positions (T, U, 3)``; ``coupling_db (T, U, C)`` (as in
    :func:`rt_link_budget`); ``retraced (T,)`` marks the slots where the
    paths were traced again (in between each path turns with its Doppler
    shift); ``lb``: the link budget of the first slot (serving cells,
    powers); ``n_prb``, ``scs``, ``samples_per_rbg``: the resource layout of
    ``freqs``."""

    H: np.ndarray
    positions: np.ndarray
    coupling_db: np.ndarray
    freqs: np.ndarray
    slot_s: float
    retraced: np.ndarray
    lb: LinkBudget
    n_prb: int
    scs: float
    samples_per_rbg: int

    @property
    def n_slots(self) -> int:
        return self.H.shape[0]


def rt_trajectory(net: Network, start, end=None, velocity=None, n_slots: int = 200, scene=None, tracer=None,
                  retrace_every: int = 20, n_prb: int | None = None, scs: float | None = None,
                  samples_per_rbg: int = 2, ue_antenna=None, ue_orientation=None, noise_figure_db: float = 7.0,
                  bs_antenna=None, seed: int | None = 0, **tracer_kw) -> RTTrajectory:
    """Re-trace users moving in straight lines and return the channel of
    every slot.

    Users start at ``start (U, 3)`` and move either to ``end (U, 3)`` over the
    ``n_slots`` slots or with ``velocity (U, 3)`` m/s. Every
    ``retrace_every`` slots the paths are traced again at the users' current
    positions (all sites at once); in between every path keeps its geometry
    and turns by its Doppler shift. The slot is 1 ms / 2^mu for the
    subcarrier spacing ``scs`` (default 30 kHz below 10 GHz, else 120 kHz);
    the frequency samples are those of :func:`sample_frequencies` for
    ``n_prb`` PRBs (default 90 % of the bandwidth), so
    :meth:`BatchedSimulation.from_trajectory` can run on them directly."""
    require_one_carrier(net, "rt_trajectory")
    rng = np.random.default_rng(seed)
    start = np.atleast_2d(np.asarray(start, float))
    U = len(start)
    fc = float(net.cells[0].fc)
    scs = float(scs or (30e3 if fc < 10e9 else 120e3))
    slot_s = 1e-3 / 2 ** int(round(math.log2(scs / 15e3)))
    n_prb = int(n_prb or max(1, int(net.cells[0].bandwidth * 0.9 // (12 * scs))))
    freqs = sample_frequencies(n_prb, scs, samples_per_rbg)
    if velocity is None:
        if end is None:
            raise ValueError("give end or velocity")
        velocity = (np.atleast_2d(np.asarray(end, float)) - start) / max((n_slots - 1) * slot_s, 1e-12)
    velocity = np.broadcast_to(np.asarray(velocity, float), (U, 3)).copy()
    rt = _tracer(scene, tracer, tracer_kw)
    if ue_orientation is None:
        bearing = np.rad2deg(np.arctan2(velocity[:, 1], velocity[:, 0]))
        ue_orientation = np.c_[bearing, np.zeros(U), np.zeros(U)]
    T = int(n_slots)
    times = np.arange(T) * slot_s
    pos = start[None] + times[:, None, None] * velocity[None]
    Hs, cps, re, lb0 = None, np.zeros((T, U, net.n_cells)), np.zeros(T, bool), None
    step = max(int(retrace_every), 1)
    for t0 in range(0, T, step):
        ues = rt_users(positions=pos[t0], speed_kmh=np.linalg.norm(velocity, axis=1) * 3.6,
                       noise_figure_db=noise_figure_db)
        lb = rt_link_budget(net, ues, tracer=rt, ue_antenna=ue_antenna, ue_orientation=ue_orientation,
                            velocity=velocity, bs_antenna=bs_antenna, seed=int(rng.integers(1 << 31)))
        lb0 = lb0 or lb
        ch = RTNetworkChannel(lb, n_sites=int(net.site_of_cell.max()) + 1, scs=scs, n_prb=n_prb)
        t1 = min(T, t0 + step)
        dt = times[t0:t1] - times[t0]
        for u in range(U):
            coefs = ch.user_coefficients(u)
            Hu = []
            for c in range(net.n_cells):
                Cm, tau, nu = coefs[list(ch.links[u]).index(c)]
                w = np.exp(2j * np.pi * np.outer(dt, nu))                       # (dt, P)
                E = np.exp(-2j * np.pi * np.outer(freqs, tau))                  # (S, P)
                Hu.append(np.einsum("tp,sp,pnm->tsnm", w, E, Cm))
            Hu = np.stack(Hu, 1)                                                # (dt, C, S, Nr, Nt)
            if Hs is None:
                Hs = np.zeros((T, U) + Hu.shape[1:], np.complex64)
            Hs[t0:t1, u] = Hu
        cps[t0:t1] = lb.coupling_db[None]
        re[t0] = True
    return RTTrajectory(Hs, pos, cps, freqs, slot_s, re, lb0, n_prb, scs, int(samples_per_rbg))


# --------------------------------------------------------------------------- #
# network maps
# --------------------------------------------------------------------------- #

@dataclass
class NetworkMap:
    """Maps of a network on a :class:`~propagon.radiomap.MapSurface`.

    ``rx_dbm (C, M)`` received power of every cell (best beam of its codebook
    when one is given), ``serving (M,)``, ``sinr_db (M,)`` with every other
    cell at ``load`` (share of its power), ``se (M,)`` bit/s/Hz from the NR
    MCS table at 10 % BLER (:meth:`LinkAbstraction.thresholds_db`) and
    ``rate_mbps (M,)`` the cell's spectral efficiency times its bandwidth,
    shared equally among ``users_per_cell`` (rate of one user of a loaded
    cell). ``radio_map``: the :class:`~propagon.radiomap.RadioMap`."""

    surface: object
    rx_dbm: np.ndarray
    serving: np.ndarray
    sinr_db: np.ndarray
    se: np.ndarray
    rate_mbps: np.ndarray
    noise_dbm: float
    radio_map: object
    info: dict = field(default_factory=dict)

    def grid(self, values):
        return self.surface.grid(values)

    def summary(self, sinr_db: float = -5.0) -> dict:
        ok = self.surface.valid & np.isfinite(self.sinr_db)
        s = self.sinr_db[ok]
        return dict(points=int(ok.sum()), coverage=float(np.mean(s >= sinr_db)) if s.size else 0.0,
                    sinr_db_median=float(np.median(s)) if s.size else float("nan"),
                    sinr_db_p5=float(np.percentile(s, 5)) if s.size else float("nan"),
                    se_mean=float(self.se[ok].mean()) if s.size else 0.0,
                    rate_mbps_median=float(np.median(self.rate_mbps[ok])) if s.size else 0.0,
                    cells_serving={int(c): int(np.sum(self.serving[ok] == c)) for c in np.unique(self.serving[ok])})


def network_map(net: Network, surface, scene=None, tracer=None, load: float = 1.0, codebooks=None,
                users_per_cell: float = 1.0, noise_figure_db: float = 7.0, abstraction=None, rx_antenna=None,
                **tracer_kw) -> NetworkMap:
    """Serving cell, SINR, spectral efficiency and rate maps of ``net`` on
    ``surface``, ray traced (:func:`propagon.radiomap.radio_map` with every
    cell's antenna, orientation and power). ``codebooks``: optional list (one
    per cell) of beam codebooks (B, ports); each point then sees the best beam
    of its serving cell and the average beam power of the others."""
    from ..coverage import Site
    from ..radiomap import radio_map
    from .abstraction import MIESMAbstraction
    require_one_carrier(net, "network_map")
    fc = float(net.cells[0].fc)
    bw = float(net.cells[0].bandwidth)
    sites = [Site(c.position, c.power_dbm, c.antenna, c.azimuth, c.downtilt, c.name or f"cell-{i}")
             for i, c in enumerate(net.cells)]
    rt = _tracer(scene, tracer, tracer_kw)
    rm = radio_map(sites, surface, fc=fc, tracer=rt, precoders=codebooks, rx_antenna=rx_antenna,
                   bandwidth=bw, noise_figure_db=noise_figure_db)
    p_tx = np.array([c.power_dbm for c in net.cells])
    best = rm.beam_gain.max(1)                                              # (C, M)
    nb = np.maximum(rm.beams, 1)
    avg = rm.beam_gain.sum(1) / nb[:, None]                                 # average beam (interference)
    with np.errstate(divide="ignore"):
        rx_best = 10 * np.log10(np.maximum(best, 1e-300)) + p_tx[:, None]
        rx_avg = 10 * np.log10(np.maximum(avg, 1e-300)) + p_tx[:, None]
    serving = np.argmax(rx_best, 0)
    M = surface.n
    noise = float(thermal_noise_dbm(bw, noise_figure_db))
    s_lin = 10 ** (rx_best[serving, np.arange(M)] / 10)
    i_lin = (10 ** (rx_avg / 10)).sum(0) - 10 ** (rx_avg[serving, np.arange(M)] / 10)
    sinr = 10 * np.log10(np.maximum(s_lin, 1e-300) / (load * i_lin + 10 ** (noise / 10)))
    sinr = np.where(surface.valid & (s_lin > 1e-290), sinr, np.nan)
    ab = abstraction or MIESMAbstraction()
    thr = np.maximum.accumulate(ab.thresholds_db(10, 0.1))
    se_tab = np.array([m.se for m in ab.mcs])
    i = np.searchsorted(thr, np.nan_to_num(sinr, nan=-99.0), side="right") - 1
    se = np.where(i >= 0, se_tab[np.maximum(i, 0)], 0.0)
    se = np.where(np.isfinite(sinr), se, 0.0)
    eff = ab.n_re(1) / (12 * 14)                                            # overhead share (DM-RS, control)
    rate = se * eff * bw * 0.9 / 1e6 / max(users_per_cell, 1e-9)
    return NetworkMap(surface, rx_best, serving, sinr, se, rate, noise, rm,
                      dict(load=load, bandwidth=bw, fc=fc, users_per_cell=users_per_cell))
