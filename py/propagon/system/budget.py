"""Large-scale link budget of a network (Propagon System 1.0, module 1).

For every user and every cell: TR 38.901 path loss and LOS state, shadow
fading drawn together with the other large-scale parameters (Table 7.5-6
cross-correlations, one draw per user and site, shared by the site's
sectors), O2I building or car penetration loss, and the BS antenna gain
towards the user in the LOS direction. This is the "coupling loss" of the
3GPP calibration campaigns; cell association, received powers, wideband SINR
and geometry follow from it.

    net = Network.preset("38.901-UMa")
    ues = net.drop_ues(10, seed=1)
    lb = link_budget(net, ues, seed=1)
    lb.serving, lb.coupling_serving_db, lb.sinr_db, lb.geometry_db

With ``spatial_consistency=True`` the LOS state and the shadow fading come
from spatially correlated random fields (one per site and link state, with
the decorrelation distances of the scenario tables, TR 38.901 Sec. 7.6.3),
so nearby users and maps see consistent shadowing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..antenna import array_gain_db
from ..random_fields import GaussianField, _phi
from ..scenarios.tr38901 import LSP_NAMES, RMa, car_loss, get_scenario, o2i_loss
from ..simulation import psd_sqrt
from .network import Network, UEs

STATES = ("LOS", "NLOS", "O2I")


def thermal_noise_dbm(bandwidth: float, noise_figure_db: float) -> float:
    """-174 dBm/Hz + 10 log10(bandwidth) + noise figure."""
    return -174.0 + 10 * np.log10(bandwidth) + noise_figure_db


def _db(x):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(x)


@dataclass
class LinkBudget:
    """Large-scale results for ``U`` users and ``C`` cells.

    ``coupling_db (U, C)``: path gain including BS and UE antenna gains, O2I
    / car loss and shadowing (negative dB; "coupling loss" in 3GPP is its
    magnitude). ``pathloss_db`` is the path loss alone, ``los (U, C)`` the
    link state, ``lsp_z (U, C, 7)`` the correlated standard-normal LSP draw
    of each link (SF, K, DS, ASD, ASA, ZSD, ZSA order) for later
    small-scale generation. ``serving (U,)`` comes from the association rule;
    ``rx_dbm (U, C)`` is the total received power of every cell."""

    network: Network
    ues: UEs
    coupling_db: np.ndarray
    pathloss_db: np.ndarray
    los: np.ndarray
    antenna_gain_db: np.ndarray
    lsp_z: np.ndarray
    serving: np.ndarray
    rx_dbm: np.ndarray
    noise_dbm: np.ndarray
    association: str = "rsrp"
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @property
    def n_ues(self) -> int:
        return self.coupling_db.shape[0]

    @property
    def _u(self):
        return np.arange(self.n_ues)

    @property
    def coupling_serving_db(self) -> np.ndarray:
        return self.coupling_db[self._u, self.serving]

    @property
    def rsrp_dbm(self) -> np.ndarray:
        """Serving received power per 15 kHz subcarrier (RSRP-like, dBm)."""
        bw = np.array([c.bandwidth for c in self.network.cells])
        return self.rx_dbm[self._u, self.serving] - 10 * np.log10(bw[self.serving] / 15e3)

    def cochannel(self) -> np.ndarray:
        """(C, C) True where two cells share a carrier (and interfere)."""
        f = np.array([c.fc for c in self.network.cells])
        return np.isclose(f[:, None], f[None, :], rtol=1e-6)

    def sinr_db(self, load=1.0, noise: bool = True) -> np.ndarray:
        """Downlink wideband SINR (dB) of every user to its serving cell.

        ``load`` (scalar or per cell, 0..1) scales each interferer's power:
        1 is the full-buffer worst case of the calibration campaigns.
        ``noise=False`` gives the geometry (SIR)."""
        load = np.broadcast_to(np.asarray(load, float), (self.network.n_cells,))
        rx = 10 ** (self.rx_dbm / 10)
        co = self.cochannel()[self.serving]                       # (U, C)
        s = rx[self._u, self.serving]
        i = (rx * load[None] * co).sum(1) - s * load[self.serving]
        n = 10 ** (self.noise_dbm / 10) if noise else 0.0
        return _db(s / np.maximum(i + n, 1e-300))

    @property
    def geometry_db(self) -> np.ndarray:
        """Wideband SIR without noise (the 3GPP "geometry")."""
        return self.sinr_db(noise=False)

    @property
    def los_serving(self) -> np.ndarray:
        return self.los[self._u, self.serving]

    def users_per_cell(self) -> np.ndarray:
        return np.bincount(self.serving, minlength=self.network.n_cells)

    def summary(self) -> dict:
        s = self.sinr_db()
        g = self.geometry_db
        cl = self.coupling_serving_db
        per = self.users_per_cell()
        lay = {}
        for name in self.network.layers:
            idx = self.network.cells_in(name)
            m = np.isin(self.serving, idx)
            lay[name] = dict(users=int(m.sum()), share=round(float(m.mean()), 3),
                             median_sinr_db=round(float(np.median(s[m])), 2) if m.any() else None)
        return dict(users=self.n_ues, cells=self.network.n_cells,
                    coupling_loss_db=dict(p5=round(float(np.percentile(-cl, 5)), 2),
                                          p50=round(float(np.median(-cl)), 2),
                                          p95=round(float(np.percentile(-cl, 95)), 2)),
                    geometry_db=dict(p5=round(float(np.percentile(g, 5)), 2), p50=round(float(np.median(g)), 2),
                                     p95=round(float(np.percentile(g, 95)), 2)),
                    sinr_db=dict(p5=round(float(np.percentile(s, 5)), 2), p50=round(float(np.median(s)), 2),
                                 p95=round(float(np.percentile(s, 95)), 2)),
                    los_share=round(float(self.los_serving[~self.ues.indoor].mean()) if (~self.ues.indoor).any()
                                    else 0.0, 3),
                    users_per_cell=dict(min=int(per.min()), mean=round(float(per.mean()), 2), max=int(per.max())),
                    layers=lay)


# --------------------------------------------------------------------------- #

class RMaLMLC(RMa):
    """RMa with the low-mobility large-cell (LMLC) NLOS path loss of Report
    ITU-R M.2412-0 Table A1-5: PL_NLOS = max(PL_LOS, PL'_NLOS - 12 dB), for
    d_2D up to 21 km (the Rural-eMBB configuration C, ISD 6 km)."""

    name = "RMa-LMLC"

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        shape = np.broadcast(np.asarray(d2d), np.asarray(h_ut), np.asarray(los)).shape
        pl_l, sf_l = RMa.pathloss(self, d2d, d3d, h_bs, h_ut, fc, np.ones(shape, bool), u_env)
        pl_n, sf_n = RMa.pathloss(self, d2d, d3d, h_bs, h_ut, fc, np.zeros(shape, bool), u_env)
        # RMa gives max(PL_LOS, PL'_NLOS), so max(PL_LOS, that - 12) = max(PL_LOS, PL'_NLOS - 12)
        return np.where(los, pl_l, np.maximum(pl_l, pl_n - 12.0)), np.where(los, sf_l, sf_n)


def _inf_sh_large():
    """InF-SH in the 300 m x 150 m x 10 m hall (TR 38.901 Table 7.8-7, Report ITU-R M.2577-0 clause 8.3.5)."""
    from ..scenarios.tr38901 import InF
    return InF("SH", hall=(300.0, 150.0, 10.0))


#: scenarios that exist only in Propagon System (name -> class or function that builds it)
SYSTEM_SCENARIOS = {"RMa-LMLC": RMaLMLC, "InF-SH-300x150": _inf_sh_large}


def resolve_scenario(name, release=None):
    """Scenario object for a cell's ``scenario``: the TR 38.901 scenarios of
    :func:`propagon.scenarios.get_scenario` (``release`` applies to UMa and
    UMi) plus :data:`SYSTEM_SCENARIOS`."""
    if isinstance(name, str) and name in SYSTEM_SCENARIOS:
        return SYSTEM_SCENARIOS[name]()
    return get_scenario(name, release if name in ("UMa", "UMi") else None)


def _scenario(name, release):
    return resolve_scenario(name, release)


def link_budget(net: Network, ues: UEs, seed: int | None = 0, release: int = 19,
                association: str = "rsrp", bias_db: dict | None = None,
                spatial_consistency: bool = False, shadowing: bool = True, rng=None,
                n_sinusoids: int = 256, los_mode: str = "random") -> LinkBudget:
    """Large-scale link budget of every user to every cell.

    ``association``: ``"rsrp"`` (strongest received power per subcarrier plus
    ``bias_db[layer]``, range extension for small cells) or ``"coupling"``
    (smallest coupling loss, as in the TR 38.901 calibration: "based on
    path loss considering the LOS angle"). ``release`` picks the UMa / UMi
    LSP tables (19: TR 38.901 V19, 18: before the 7-24 GHz update).
    ``shadowing=False`` removes shadow fading (median maps).

    ``spatial_consistency=True`` draws the LOS state and the shadow fading
    of every site from 2-D random fields (exponential correlation with the
    scenario's LOS and SF decorrelation distances, ``n_sinusoids`` sinusoids
    each); the other large-scale parameters stay independent per link.

    ``los_mode="expected"`` replaces the random LOS state by the LOS-probability
    weighted path gain, p G_LOS + (1 - p) G_NLOS (``los`` is then p >= 0.5); with
    ``shadowing=False`` this gives smooth average maps."""
    if los_mode not in ("random", "expected"):
        raise ValueError("los_mode must be 'random' or 'expected'")
    rng = rng or np.random.default_rng(seed)
    U, C = len(ues), net.n_cells
    geo = net.geometry(ues.position)
    d2d, d3d = geo["d2d"], geo["d3d"]
    h_ut = ues.height
    site = net.site_of_cell
    pl = np.zeros((U, C))
    los = np.zeros((U, C), bool)
    z_all = np.zeros((U, C, len(LSP_NAMES)))
    sf_all = np.zeros((U, C))
    o2i = np.zeros((U, C))

    # group cells by (scenario, carrier); one draw per (UE, site) inside a group
    groups = {}
    for i, c in enumerate(net.cells):
        groups.setdefault((c.scenario, round(c.fc), round(c.height, 3)), []).append(i)
    fields = {}
    if spatial_consistency:
        # every field first, before any draw whose size depends on the number of users:
        # a user then gets the same LOS state and shadow fading in every drop of the same
        # seed that contains it (nested drops, see kpi.run_loads)
        for (scen, fc, h_bs), idx in groups.items():
            sc = _scenario(scen, release)
            names = ("LOS", "NLOS", "O2I") if not sc.indoor else ("LOS", "NLOS", "NLOS")
            par = [sc.params(nm, fc / 1e9, 100.0, 1.5, h_bs) for nm in names]
            for s in np.unique(site[np.asarray(idx)]):
                if ("los", scen, fc, int(s)) not in fields:
                    fields[("los", scen, fc, int(s))] = GaussianField(sc.los_corr_dist, rng, n_sinusoids)
                for st in range(3):
                    key = ("sf", scen, fc, int(s), st)
                    if key not in fields:
                        cd = par[st].corr_dist.get("SF", 10.0) if isinstance(par[st].corr_dist, dict) else 10.0
                        fields[key] = GaussianField(max(float(cd), 1.0), rng, n_sinusoids)
    for (scen, fc, h_bs), idx in groups.items():
        idx = np.asarray(idx)
        sc = _scenario(scen, release)
        f = fc / 1e9
        sites_g, inv = np.unique(site[idx], return_inverse=True)
        first = np.array([idx[inv == k][0] for k in range(len(sites_g))])     # one cell per site
        dd, d3 = d2d[:, first], d3d[:, first]
        indoor = ues.indoor[:, None] & (not sc.indoor)
        d_in = np.where(indoor, ues.d_in[:, None], 0.0)
        d_out = np.maximum(dd - d_in, 0.0)
        p_los = sc.los_probability(d_out, h_ut[:, None], h_bs)
        names = ("LOS", "NLOS", "O2I") if not sc.indoor else ("LOS", "NLOS", "NLOS")
        par = [sc.params(nm, f, 100.0, 1.5, h_bs) for nm in names]
        if spatial_consistency:
            u_los = np.empty_like(dd)
            for k, s in enumerate(sites_g):
                xy = ues.position[:, :2] - (geo["image"][:, first[k]] - net.cells[first[k]].position[:2])
                u_los[:, k] = _phi(fields[("los", scen, fc, int(s))](xy))
        else:
            u_los = rng.random(dd.shape)
        lo = u_los < p_los
        u_env = rng.random((2,) + dd.shape)
        if los_mode == "expected":
            lo = p_los >= 0.5
            p_l, s_l = sc.pathloss(dd, d3, h_bs, h_ut[:, None], f, np.ones_like(lo), u_env=u_env)
            p_n, s_n = sc.pathloss(dd, d3, h_bs, h_ut[:, None], f, np.zeros_like(lo), u_env=u_env)
            pw = np.clip(p_los, 0.0, 1.0)
            p = -10 * np.log10(pw * 10 ** (-np.asarray(p_l) / 10) + (1 - pw) * 10 ** (-np.asarray(p_n) / 10))
            sf_sig = np.where(lo, s_l, s_n)
        else:
            p, sf_sig = sc.pathloss(dd, d3, h_bs, h_ut[:, None], f, lo, u_env=u_env)
        state = np.where(indoor, 2, np.where(lo, 0, 1))
        sq = [psd_sqrt(q.corr) for q in par]
        if spatial_consistency:
            # shadow fading (first LSP; the Cholesky factor keeps it uncorrelated with the
            # other draws) from one field per site and state; the other LSPs per link
            z = rng.standard_normal(dd.shape + (len(LSP_NAMES),))
            for k, s in enumerate(sites_g):
                xy = ues.position[:, :2] - (geo["image"][:, first[k]] - net.cells[first[k]].position[:2])
                for st in range(3):
                    m = state[:, k] == st
                    if not m.any():
                        continue
                    z[m, k, 0] = fields[("sf", scen, fc, int(s), st)](xy[m])
        else:
            z = rng.standard_normal(dd.shape + (len(LSP_NAMES),))
        xs = np.zeros_like(z)
        for k in range(3):
            m = state == k
            if m.any():
                xs[m] = z[m] @ sq[k].T
        sf = sf_sig * xs[..., 0] if shadowing else np.zeros_like(dd)
        loss_o2i = np.zeros_like(dd)
        if indoor.any():
            rel = getattr(sc, "release", 19)
            model = ues.o2i_model
            hl = np.broadcast_to(ues.high_loss[:, None], dd.shape)
            # one O2I draw per UE (UT-specific penetration), the same towards every site
            one = o2i_loss(f, hl[:, :1], d_in[:, :1], rng, release=rel, model=model)
            loss_o2i = np.where(indoor, np.broadcast_to(one, dd.shape), 0.0)
        if ues.in_car.any():
            loss_o2i = loss_o2i + np.where(ues.in_car, car_loss(rng, size=U), 0.0)[:, None]
        pl[:, idx] = p[:, inv]
        los[:, idx] = lo[:, inv]
        z_all[:, idx] = xs[:, inv]
        sf_all[:, idx] = sf[:, inv]
        o2i[:, idx] = loss_o2i[:, inv]

    # BS antenna gain towards each UE (LOS direction)
    gain = np.zeros((U, C))
    for i, c in enumerate(net.cells):
        if c.antenna is None:
            continue
        ant = c.antenna if c.antenna.fc else c.antenna.with_fc(c.fc)
        gain[:, i] = array_gain_db(ant, geo["zenith"][:, i], geo["azimuth"][:, i],
                                   orientation=(c.azimuth, c.downtilt, 0.0))
    coupling = -pl + sf_all - o2i + gain + ues.antenna_gain_db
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
    return LinkBudget(net, ues, coupling, pl, los, gain, z_all, serving, rx, noise, association,
                      info=dict(release=release, spatial_consistency=spatial_consistency, shadowing=shadowing,
                                sf_db=sf_all, o2i_db=o2i, bias_db=dict(bias_db or {})))


def sinr_map(net: Network, x, y, z: float = 1.5, seed: int | None = 0, shadowing: bool = True,
             association: str = "rsrp", bias_db: dict | None = None, release: int = 19,
             n_sinusoids: int = 128, los_mode: str = "random") -> dict:
    """Best-server, SINR, geometry and coupling-loss maps on the grid ``x`` by
    ``y`` (outdoor receivers at height ``z``) with spatially consistent
    LOS states and shadowing. ``shadowing=False, los_mode="expected"`` gives
    the average map (LOS-probability weighted path gain, no shadowing).
    Returns arrays of shape (ny, nx)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X, Y = np.meshgrid(x, y)
    n = X.size
    ues = UEs(np.c_[X.ravel(), Y.ravel(), np.full(n, float(z))], np.zeros(n, bool), np.zeros(n, bool),
              np.zeros(n, bool), np.zeros(n), np.ones(n, int), net.ue_noise_figure_db, net.ue_antenna_gain_db)
    lb = link_budget(net, ues, seed=seed, spatial_consistency=True, shadowing=shadowing, association=association,
                     bias_db=bias_db, release=release, n_sinusoids=n_sinusoids, los_mode=los_mode)
    shp = X.shape
    return dict(x=x, y=y, best_server=lb.serving.reshape(shp), sinr_db=lb.sinr_db().reshape(shp),
                geometry_db=lb.geometry_db.reshape(shp), coupling_db=lb.coupling_serving_db.reshape(shp),
                los=lb.los_serving.reshape(shp), budget=lb)
