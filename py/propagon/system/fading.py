"""Small-scale channels of a whole network (Propagon System 1.0, module 2).

:class:`NetworkChannel` turns a :class:`~propagon.system.LinkBudget` into
MIMO channel matrices per resource block for every user and its strongest
cells, so that schedulers and receivers can work on frequency-selective,
time-varying channels:

    lb = link_budget(net, ues, seed=1)
    ch = NetworkChannel(lb, n_sites=7, ue_antenna=ue_array, seed=1)
    H = ch.response(t=0.0)            # list: H[u] (L_u, K, Nr, Nt) complex
    ch.wideband_power_db(port=0)      # (U, C) received power gain incl. fading

For every user and each of its ``n_sites`` strongest sites one cluster set
is generated with the TR 38.901 Sec. 7.5 procedure (steps 5 to 11: delays,
powers, angles, ray coupling, XPRs and phases; LOS ray with the Ricean K
factor) from the correlated large-scale parameters already drawn by the link
budget, so shadowing, K factor and spreads of one link are consistent; the
site's sectors share the cluster set and differ only in their antennas.
The channel coefficients follow eq. 7.5-22 / 7.5-28 (polarized antenna
fields of the BS ports and UE elements, element phases, Doppler from the UE
velocity), evaluated at the centre frequency of every resource block. Cells
outside the explicit set contribute their large-scale power (fast fading
averages out over the band), see :meth:`NetworkChannel.residual_dbm`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..antenna import AntennaArray
from ..clusters import generate_clusters
from ..geometry import SPEED_OF_LIGHT
from ..scenarios.tr38901 import LSP_NAMES
from .budget import LinkBudget, resolve_scenario
from .network import require_one_carrier


def _unit(theta_deg, phi_deg):
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)


def _port_response(arr, dirs, orientation, lam):
    """Polarized port response (R, P, 2) of ``arr`` towards unit ``dirs``
    (R, 3): theta and phi field components including the element phases and
    the element-to-port weights."""
    ft, fp = arr.field_gcs(dirs, orientation)                      # (R, E)
    pos = arr.positions_gcs(orientation)                           # (E, 3)
    ph = np.exp(1j * 2 * np.pi / lam * (dirs @ pos.T))             # (R, E)
    W = arr.port_weights()
    et, ep = ft * ph, fp * ph
    if W is not None:
        et, ep = et @ W, ep @ W
    return np.stack([et, ep], -1)                                   # (R, P, 2)


class PortPattern:
    """Port patterns of an array, precomputed on a zenith/azimuth grid in the
    array's local coordinates relative to each port's phase centre.

    A port's complex pattern (theta and phi field) is the weighted sum of its
    elements' fields and phases; relative to the port's phase centre it varies
    slowly with angle, so it is interpolated bilinearly, and the phase of the
    centre is applied exactly. This replaces one complex exponential per
    element and ray by one per port and ray. ``res_deg`` is the grid step."""

    def __init__(self, arr, lam: float, res_deg: float = 1.0):
        from ..geometry import unit_vector
        self.res = float(res_deg)
        th = np.deg2rad(np.arange(0.0, 180.0 + 1e-9, self.res))
        ph = np.deg2rad(np.arange(-180.0, 180.0 + 1e-9, self.res))
        T, P = np.meshgrid(th, ph, indexing="ij")
        d = unit_vector(T, P)                                           # (Nt, Np, 3)
        pos = arr.element_positions()                                   # (E, 3)
        W = arr.port_weights()
        if W is None:
            W = np.eye(pos.shape[0])
        w2 = np.abs(W) ** 2
        self.centres = (w2.T @ pos) / np.maximum(w2.sum(0), 1e-30)[:, None]   # (Pp, 3)
        n_p = W.shape[1]
        out = np.zeros(T.shape + (n_p, 2), complex)
        k = 2 * np.pi / lam
        shared = getattr(arr, "element_pattern", None)
        if shared is not None and hasattr(arr, "_interp") and arr.n_patterns < pos.shape[0]:
            # elements share a few sampled patterns (PatternArray): field = pattern x array factor
            ut, up = arr._interp(np.pi / 2 - T, P)                      # (Nt, Np, K) distinct patterns
            af_cache = {}
            for q in range(n_p):
                e = np.nonzero(np.abs(W[:, q]) > 0)[0]
                for kp in np.unique(shared[e]):
                    ee = e[shared[e] == kp]
                    off = pos[ee] - self.centres[q]
                    w = W[ee, q]
                    w0 = w[0] / abs(w[0])                  # sub-arrays that differ by a phase share one AF
                    key = ((np.round(off, 9) + 0.0).tobytes(), (np.round(w / w0, 9) + 0.0).tobytes())
                    if key not in af_cache:
                        af_cache[key] = np.exp(1j * k * (d @ off.T)) @ (w / w0)          # (Nt, Np)
                    af = af_cache[key] * w0
                    out[..., q, 0] += ut[..., kp] * af
                    out[..., q, 1] += up[..., kp] * af
        else:
            ft, fp = arr.field_local(T, P)                              # (Nt, Np, E)
            for q in range(n_p):
                e = np.nonzero(np.abs(W[:, q]) > 0)[0]
                ph_e = np.exp(1j * k * (d @ (pos[e] - self.centres[q]).T))  # (Nt, Np, e)
                out[..., q, 0] = (ft[..., e] * ph_e) @ W[e, q]
                out[..., q, 1] = (fp[..., e] * ph_e) @ W[e, q]
        self.grid = out
        self.k = k

    def response(self, dirs, R):
        """(n, Pp, 2) global theta/phi port fields towards global unit ``dirs``
        (n, 3) for array rotations ``R`` (n, 3, 3), phases included."""
        from ..geometry import angles_of, phi_hat, theta_hat
        dl = np.einsum("nji,nj->ni", R, dirs)
        tl, pl = angles_of(dl)
        x = np.rad2deg(tl) / self.res
        y = (np.rad2deg(pl) + 180.0) / self.res
        i0 = np.clip(np.floor(x).astype(int), 0, self.grid.shape[0] - 2)
        j0 = np.clip(np.floor(y).astype(int), 0, self.grid.shape[1] - 2)
        fx = (x - i0)[:, None, None]
        fy = (y - j0)[:, None, None]
        g = self.grid
        v = ((1 - fx) * (1 - fy) * g[i0, j0] + fx * (1 - fy) * g[i0 + 1, j0]
             + (1 - fx) * fy * g[i0, j0 + 1] + fx * fy * g[i0 + 1, j0 + 1])     # (n, Pp, 2) local
        th_l = np.einsum("nij,nj->ni", R, theta_hat(tl, pl))
        ph_l = np.einsum("nij,nj->ni", R, phi_hat(pl))
        tg, pg = angles_of(dirs)
        th_g, ph_g = theta_hat(tg, pg), phi_hat(pg)
        c_tt = np.sum(th_l * th_g, -1)[:, None]
        c_pt = np.sum(ph_l * th_g, -1)[:, None]
        c_tp = np.sum(th_l * ph_g, -1)[:, None]
        c_pp = np.sum(ph_l * ph_g, -1)[:, None]
        et = v[..., 0] * c_tt + v[..., 1] * c_pt
        ep = v[..., 0] * c_tp + v[..., 1] * c_pp
        cg = np.einsum("nij,pj->npi", R, self.centres)                 # rotated centres (n, Pp, 3)
        ph = np.exp(1j * self.k * np.einsum("ni,npi->np", dirs, cg))
        return np.stack([et * ph, ep * ph], -1)


def _phasors(f, tau, nu, t, uniform):
    """exp(-j 2 pi (f tau - nu t)) for frequencies ``f`` (K,) and rays (R,);
    for uniformly spaced ``f`` by a running product (one exponential per ray)."""
    if not uniform:
        return np.exp(-1j * 2 * np.pi * (f[:, None] * tau[None] - nu[None] * t))
    e0 = np.exp(-1j * 2 * np.pi * (f[0] * tau - nu * t))
    step = np.exp(-1j * 2 * np.pi * (f[1] - f[0]) * tau)
    E = np.empty((len(f), len(tau)), complex)
    E[0] = e0
    np.cumprod(np.broadcast_to(step, (len(f) - 1, len(tau))), axis=0, out=E[1:])
    E[1:] *= e0
    return E


def _link_response(C, tau, nu, f, ts, uniform):
    """sum_r C_r exp(-j 2 pi (f tau_r - nu_r t)) for frequencies ``f`` (K,)
    and times ``ts`` (T,): (T, K, Nr, Nt). Rays with the same delay (the
    rays of one cluster or sub-cluster) are first summed with their Doppler
    phases, then the delays are applied once per group."""
    R, Nr, Nt = C.shape
    d = np.diff(tau)
    if np.all(d >= 0):                                                # rays sorted by delay
        order = slice(None)
        starts = np.r_[0, np.flatnonzero(d) + 1]
    else:
        order = np.argsort(tau, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(tau[order])) + 1]
    taus = tau[order][starts]
    Cf = C.reshape(R, Nr * Nt)[order]
    W = np.exp(1j * 2 * np.pi * np.outer(ts, nu[order]))             # (T, R) Doppler phases
    G = np.add.reduceat(W[:, :, None] * Cf[None], starts, axis=1)     # (T, N_tau, Nr Nt)
    E = _phasors(f, taus, np.zeros_like(taus), 0.0, uniform)          # (K, N_tau)
    return np.einsum("kn,tnm->tkm", E, G).reshape(len(ts), len(f), Nr, Nt)


@dataclass
class LinkRays:
    """Rays of one (UE, site) link: delays (s), complex polarization matrices
    already scaled by the ray amplitude, departure and arrival unit vectors."""
    tau: np.ndarray
    pol: np.ndarray        # (R, 2, 2)
    d_tx: np.ndarray       # (R, 3) from the BS
    d_rx: np.ndarray       # (R, 3) from the UE
    los: bool
    k_factor: float
    ds: float              # rms delay spread used (s)


def site_rays(lb: LinkBudget, u: int, s: int, rng, release: int = 19, geo: dict | None = None,
              cache: dict | None = None) -> "LinkRays":
    """Rays of the link between user ``u`` and site ``s`` (TR 38.901 Sec. 7.5
    steps 5 to 11) from the correlated large-scale parameters of the link
    budget; the sectors of a site share them. ``geo``: the network geometry
    for the users (computed if ``None``); ``cache``: a dict for scenario
    objects shared between calls."""
    net, ues = lb.network, lb.ues
    if geo is None:
        geo = net.geometry(ues.position)
    cache = {} if cache is None else cache
    c0 = int(np.flatnonzero(net.site_of_cell == s)[0])
    cell = net.cells[c0]
    key = (cell.scenario, round(cell.fc))
    if key not in cache:
        cache[key] = resolve_scenario(cell.scenario, release)
    sc = cache[key]
    f = cell.fc / 1e9
    indoor = bool(ues.indoor[u]) and not sc.indoor
    los = bool(lb.los[u, c0]) and not indoor
    st = "O2I" if indoor else ("LOS" if los else "NLOS")
    if sc.indoor and st == "O2I":
        st = "NLOS"
    p = sc.link_params(st, f, float(geo["d2d"][u, c0]), float(ues.height[u]), cell.height,
                       outdoor_los=bool(lb.los[u, c0]))
    x = lb.lsp_z[u, c0]
    lsp = {}
    for nm in LSP_NAMES[2:]:
        v = 10 ** (p.mu[nm] + p.sigma[nm] * x[_LSP_IDX[nm]])
        lsp[nm] = min(v, 104.0) if nm in ("ASD", "ASA") else (min(v, 52.0) if nm[0] == "Z" else v)
    lsp["K"] = p.mu["K"] + p.sigma["K"] * x[_LSP_IDX["K"]] if los else -np.inf
    aod, zod = float(geo["azimuth"][u, c0]), float(geo["zenith"][u, c0])
    la = dict(aod=aod, zod=zod, aoa=aod + 180.0, zoa=180.0 - zod)
    cs = generate_clusters(p, lsp, los, la, st == "O2I", rng)
    return NetworkChannel._rays(cs, la, los)


_LSP_IDX = {nm: i for i, nm in enumerate(LSP_NAMES)}


@dataclass
class NetworkChannel:
    """Fast-fading channels of every UE to its strongest sites.

    ``lb``: the link budget (positions, LOS states, LSP draws, coupling).
    ``n_sites``: explicit sites per UE (the strongest by coupling; all their
    sectors are explicit links). ``ue_antenna``: UE array (default one
    isotropic V element); ``ue_orientation``: (U, 3) bearing / downtilt /
    slant in degrees (default: random bearing, 0, 0). ``bs_antenna``:
    optional array replacing every cell's antenna for the fading channel.
    ``n_prb`` resource blocks of ``12 * scs`` Hz centred on the carrier
    (default: as many as fit in the cell bandwidth). ``velocity``: (U, 3) m/s
    (default: the drop's speeds in random horizontal directions).
    ``fast_antennas``: BS port responses from precomputed port patterns
    (:class:`PortPattern`, 1 degree grid) instead of element by element.
    ``cache``: keep every user's ray coefficients once computed (faster when
    several simulations share the channel, at the cost of memory)."""

    lb: LinkBudget
    n_sites: int = 7
    ue_antenna: object = None
    ue_orientation: np.ndarray | None = None
    bs_antenna: object = None
    scs: float = 30e3
    n_prb: int | None = None
    velocity: np.ndarray | None = None
    seed: int | None = 0
    release: int = 19
    fast_antennas: bool = True
    cache: bool = False
    rays: dict = field(default_factory=dict, repr=False)
    _patterns: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        lb, net, ues = self.lb, self.lb.network, self.lb.ues
        U = len(ues)
        require_one_carrier(net, "NetworkChannel")
        self.fc = float(net.cells[0].fc)
        self.lam = SPEED_OF_LIGHT / self.fc
        if self.ue_antenna is None:
            self.ue_antenna = AntennaArray(1, 1, "V", "omni", fc=self.fc)
        if getattr(self.ue_antenna, "fc", None) is None:
            self.ue_antenna = self.ue_antenna.with_fc(self.fc)
        if self.ue_orientation is None:
            self.ue_orientation = np.c_[rng.uniform(0, 360, U), np.zeros(U), np.zeros(U)]
        self.ue_orientation = np.asarray(self.ue_orientation, float).reshape(U, 3)
        if self.n_prb is None:
            self.n_prb = max(1, int(net.cells[0].bandwidth * 0.9 // (12 * self.scs)))
        k = np.arange(self.n_prb)
        self.f_prb = (k - (self.n_prb - 1) / 2) * 12 * self.scs           # offsets from fc (Hz)
        if self.velocity is None:
            v = (ues.speed_kmh if ues.speed_kmh is not None else np.full(U, 3.0)) / 3.6
            a = rng.uniform(0, 2 * np.pi, U)
            self.velocity = np.c_[v * np.cos(a), v * np.sin(a), np.zeros(U)]
        site = net.site_of_cell
        geo = net.geometry(ues.position)
        self._geo = geo
        # strongest sites per UE (best sector of each site)
        n_s = max(int(site.max()) + 1, 1)
        best_site = np.full((U, n_s), -np.inf)
        np.maximum.at(best_site, (np.arange(U)[:, None].repeat(net.n_cells, 1), site[None].repeat(U, 0)),
                      lb.coupling_db)
        order = np.argsort(-best_site, axis=1)[:, :min(self.n_sites, n_s)]
        srv_site = site[lb.serving]
        miss = ~(order == srv_site[:, None]).any(1)
        order[miss, -1] = srv_site[miss]                                  # the serving site is always explicit
        self.sites = order                                                # (U, S)
        self.links = [np.where(np.isin(site, order[u]))[0] for u in range(U)]   # explicit cells per UE
        cache = {}
        for u in range(U):
            for s in order[u]:
                self.rays[(u, int(s))] = site_rays(lb, u, int(s), rng, self.release, geo, cache)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _rays(cs, la, los) -> LinkRays:
        k = cs.k_factor if los else 0.0
        pw = cs.ray_powers().ravel() / (k + 1.0)
        tau = cs.ray_delays.ravel()
        ph = cs.phases.reshape(-1, 4)
        kap = cs.xpr.ravel()
        if cs.jones is not None:
            J = cs.jones.reshape(-1, 4)
            pol = np.stack([J[:, 0], J[:, 1], J[:, 2], J[:, 3]], -1).reshape(-1, 2, 2)
        else:
            ik = 1.0 / np.sqrt(kap)
            pol = np.stack([np.exp(1j * ph[:, 0]), ik * np.exp(1j * ph[:, 1]),
                            ik * np.exp(1j * ph[:, 2]), np.exp(1j * ph[:, 3])], -1).reshape(-1, 2, 2)
        if cs.eta is not None:
            pol = pol * np.sqrt(cs.eta.reshape(-1, 2, 2))
        pol = pol * np.sqrt(pw)[:, None, None]
        d_tx = _unit(cs.zod.ravel(), cs.aod.ravel())
        d_rx = _unit(cs.zoa.ravel(), cs.aoa.ravel())
        if k > 0:
            plos = np.array([[[1.0, 0.0], [0.0, -1.0]]], complex) * math.sqrt(k / (k + 1.0))
            pol = np.concatenate([plos, pol])
            tau = np.concatenate([[0.0], tau])
            d_tx = np.vstack([_unit(la["zod"], la["aod"]), d_tx])
            d_rx = np.vstack([_unit(la["zoa"], la["aoa"]), d_rx])
        w = np.abs(pol).__pow__(2).sum((1, 2))
        m = np.sum(w * tau) / np.sum(w)
        ds = float(np.sqrt(max(np.sum(w * tau ** 2) / np.sum(w) - m ** 2, 0.0)))
        o = np.argsort(tau, kind="stable")          # by delay (the LOS ray at 0 stays first)
        return LinkRays(tau[o], pol[o], d_tx[o], d_rx[o], los and k > 0, k, ds)

    def _bs_array(self, c):
        cell = self.lb.network.cells[c]
        arr = self.bs_antenna if self.bs_antenna is not None else cell.antenna
        if arr is None or getattr(arr, "fc", None) is None:
            # One frequency-bound copy per (array, carrier), kept for the life of
            # the channel: the antenna-pattern cache is keyed by the array's id,
            # and a fresh copy per call built a new pattern for almost every
            # link (about 35 MB each for a 16-element panel).
            memo = self.__dict__.setdefault("_bs_arrays", {})
            key = (id(arr), float(cell.fc))
            if key not in memo:
                bound = (AntennaArray(1, 1, "V", "omni", fc=cell.fc) if arr is None
                         else arr.with_fc(cell.fc))
                memo[key] = (arr, bound)       # holding arr keeps its id unique
            arr = memo[key][1]
        return arr, (cell.azimuth, cell.downtilt, 0.0)

    def large_scale_amplitude(self, u, c) -> float:
        """sqrt of the path gain without antenna gains (path loss, shadowing,
        O2I and car loss) of link (u, c), linear."""
        lb = self.lb
        g_db = lb.coupling_db[u, c] - lb.antenna_gain_db[u, c] - lb.ues.antenna_gain_db
        return 10 ** (g_db / 20)

    def user_coefficients(self, u):
        """Per-ray MIMO coefficients of UE ``u`` to each of its explicit cells
        ``self.links[u]``: a list of (C (R, Nr, Nt), tau (R,), nu (R,)) with the
        large-scale amplitude included and Doppler frequencies nu in Hz.
        The antenna responses of all links are evaluated in one batch per
        array type."""
        if self.cache:
            store = self.__dict__.setdefault("_coef_cache", {})
            if u not in store:
                store[u] = self._user_coefficients(u)
            return store[u]
        return self._user_coefficients(u)

    def _user_coefficients(self, u):
        net = self.lb.network
        cells = [int(c) for c in self.links[u]]
        site = net.site_of_cell
        rays = [self.rays[(u, int(site[c]))] for c in cells]
        # UE side: one call for all distinct sites
        sites = sorted({int(site[c]) for c in cells})
        d_rx = np.vstack([self.rays[(u, s)].d_rx for s in sites])
        a_rx_all = _port_response(self.ue_antenna, d_rx, self.ue_orientation[u], self.lam)
        off, a_rx = 0, {}
        for s in sites:
            n = len(self.rays[(u, s)].tau)
            a_rx[s] = a_rx_all[off:off + n]
            off += n
        # BS side: batch per array object, per-ray rotation matrices
        from ..antenna import _as_rotation
        groups = {}
        for i, c in enumerate(cells):
            arr, ori = self._bs_array(c)
            groups.setdefault(id(arr), (arr, []))[1].append((i, c, ori))
        a_tx = [None] * len(cells)
        for arr, items in groups.values():
            dirs = np.vstack([rays[i].d_tx for i, _, _ in items])
            Rm = np.concatenate([np.broadcast_to(_as_rotation(ori), (len(rays[i].tau), 3, 3))
                                 for i, _, ori in items])
            lam = SPEED_OF_LIGHT / net.cells[items[0][1]].fc
            if self.fast_antennas:
                key = (id(arr), round(lam, 12))
                if key not in self._patterns:
                    self._patterns[key] = PortPattern(arr, lam)
                A = self._patterns[key].response(dirs, Rm)
            else:
                ft, fp = arr.field_gcs(dirs, Rm)                             # (R, E)
                pos = arr.positions_gcs(Rm)                                  # (R, E, 3)
                ph = np.exp(1j * 2 * np.pi / lam * np.einsum("rk,rek->re", dirs, pos))
                W = arr.port_weights()
                et, ep = ft * ph, fp * ph
                if W is not None:
                    et, ep = et @ W, ep @ W
                A = np.stack([et, ep], -1)
            off = 0
            for i, _, _ in items:
                n = len(rays[i].tau)
                a_tx[i] = A[off:off + n]
                off += n
        out = []
        g_ue = 10 ** (self.lb.ues.antenna_gain_db / 20)
        for i, c in enumerate(cells):
            r = rays[i]
            C = np.einsum("rni,rij,rmj->rnm", a_rx[int(site[c])], r.pol, a_tx[i])
            if r.los:
                C[0] *= np.exp(-1j * 2 * np.pi * float(self._geo["d3d"][u, c]) / self.lam)
            C *= self.large_scale_amplitude(u, c) * g_ue
            out.append((C, r.tau, (r.d_rx @ self.velocity[u]) / self.lam))
        return out

    def coefficients(self, u, c):
        """(C, tau, nu) of UE ``u`` and explicit cell ``c`` (see
        :meth:`user_coefficients`)."""
        i = list(self.links[u]).index(c)
        return self.user_coefficients(u)[i]

    def response(self, t=0.0, users=None, prb=None, freqs=None) -> list:
        """Channel per resource block at time ``t`` (s): a list over users of
        arrays (L_u, K, Nr, Nt) for the explicit cells ``self.links[u]``.
        With an array of times ``t`` (T,) each entry is (T, L_u, K, Nr, Nt).
        ``prb`` selects resource blocks (default: all); ``freqs`` gives any
        other frequencies instead, as offsets from the carrier in Hz."""
        users = range(len(self.lb.ues)) if users is None else users
        if freqs is not None:
            f = np.atleast_1d(np.asarray(freqs, float))
        else:
            f = self.f_prb if prb is None else self.f_prb[np.asarray(prb)]
        uniform = len(f) > 2 and np.allclose(np.diff(f), f[1] - f[0])
        ts = np.atleast_1d(np.asarray(t, float))
        out = []
        for u in users:
            Hs = [_link_response(C, tau, nu, f, ts, uniform) for C, tau, nu in self.user_coefficients(u)]
            H = np.stack(Hs, 1)                                      # (T, L, K, Nr, Nt)
            out.append(H if np.ndim(t) else H[0])
        return out

    def residual_dbm(self) -> np.ndarray:
        """(U,) total large-scale received power (dBm) of the cells that are
        not explicit for each UE (interference without fast fading)."""
        lb = self.lb
        rx = 10 ** (lb.rx_dbm / 10)
        tot = rx.sum(1)
        for u, cells in enumerate(self.links):
            tot[u] -= rx[u, cells].sum()
        with np.errstate(divide="ignore"):
            return 10 * np.log10(np.maximum(tot, 0.0))

    def wideband_power_db(self, port: int | None = None, rx_sum: bool = True) -> np.ndarray:
        """(U, C) wideband channel power gain in dB (mean over resource blocks)
        for the explicit links (NaN elsewhere): of BS ``port`` (``None``: sum
        over ports), summed (``rx_sum``) or averaged over the UE antennas."""
        U, C = self.lb.coupling_db.shape
        out = np.full((U, C), np.nan)
        H = self.response(0.0)
        for u, cells in enumerate(self.links):
            h = H[u]
            if port is not None:
                h = h[..., port:port + 1]
            p = (np.abs(h) ** 2).sum(-1)                        # (L, K, Nr)
            p = p.sum(-1) if rx_sum else p.mean(-1)
            out[u, cells] = 10 * np.log10(p.mean(-1) + 1e-300)
        return out
