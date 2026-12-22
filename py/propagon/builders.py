"""Editable channel builders.

:meth:`Simulation.run` goes from a layout to channel coefficients in one call. A
:class:`Builder` stops in between: it holds the parameters of every link and generates
them in stages, so that a stage can be read, changed or reused before the next one.

========================  ==========================================================
stage                     what each :class:`Link` then holds
========================  ==========================================================
``"large_scale"``         ``large_scale``: state, loss, K-factor and spreads (``lsp``)
``"clusters"``            ``clusters``: delays, powers, angles, XPR, phases of the rays
``"scatterers"``          ``scatterers``: first- and last-bounce positions of the rays
``"channels"``            coefficients along the track (:meth:`Builder.channels`)
========================  ==========================================================

An unedited builder gives the same channels as :meth:`Simulation.run`. Long tracks have one
link per segment. Stochastic paths of other scenarios (:meth:`Builder.add_paths`) and clusters
at chosen places (:meth:`Builder.add_clusters`) join the paths that are already there.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .clusters import ClusterSet
from .geometry import SPEED_OF_LIGHT, angles_of, rotation_matrix
from .metrics import circular_angle_spread, rms_delay_spread
from .simulation import Channel, Scatterers, Simulation, _los_angles, _merge, _ricean_split

__all__ = ["Builder", "Link", "STAGES", "POSITION_REFERENCES", "POWER_REFERENCES"]

STAGES = ("large_scale", "clusters", "scatterers")
POSITION_REFERENCES = ("absolute", "rx", "rx-heading", "rx-full", "tx", "tx-heading", "tx-full",
                       "los-from-rx", "los-from-tx")
POWER_REFERENCES = ("freespace", "absolute", "pathloss")


@dataclass
class Link:
    """Parameters of one transmitter-receiver link (of one track segment)."""

    tx: object
    rx: object
    sim: Simulation
    snapshots: np.ndarray
    segment: int = 0
    state: str | None = None                 # forced state, or None
    large_scale: dict | None = None
    clusters: ClusterSet | None = None
    scatterers: Scatterers | None = None
    ground: object = "auto"                  # permittivity of the ground reflection, or None
    plan: dict = field(default_factory=dict, repr=False)
    _rng: list = field(default_factory=list, repr=False)

    @property
    def lsp(self) -> dict:
        """Large-scale parameters: ``DS`` [s], ``ASD``, ``ASA``, ``ZSD``, ``ZSA`` [deg],
        ``K``, ``SF`` [dB]. Change them before the clusters are generated."""
        self._need("large_scale")
        return self.large_scale["lsp"]

    @property
    def rx_position(self) -> np.ndarray:
        """Receiver position at the reference snapshot."""
        return self.rx.track.positions[self.snapshots[0]]

    @property
    def tx_position(self) -> np.ndarray:
        """Transmitter position at the reference snapshot."""
        return self.tx.positions(self.rx.track.n_snapshots)[self.snapshots[0]]

    @property
    def distance(self) -> float:
        """Distance between the terminals at the reference snapshot [m]."""
        return float(np.linalg.norm(self.tx_position - self.rx_position))

    @property
    def angles(self) -> dict:
        """Departure and arrival angles of the direct line [deg]: ``aod``, ``zod``, ``aoa``, ``zoa``."""
        a = _los_angles(self.tx_position - self.rx_position)
        return {k: float(np.ravel(v)[0]) for k, v in a.items()}

    @property
    def moves_at_both_ends(self) -> bool:
        return bool(self.tx.moving and self.rx.track.length > 0)

    def _need(self, stage):
        if getattr(self, stage) is None:
            raise ValueError(f"generate the {stage!r} stage first")

    def _run(self, stage: str):
        i = STAGES.index(stage)
        rng = copy.deepcopy(self._rng[i])
        a = (self.tx, self.rx)
        if stage == "large_scale":
            self.large_scale = self.sim.large_scale(*a, rng, self.snapshots, force_state=self.state)
        elif stage == "clusters":
            self.clusters = self.sim._clusters(*a, self.snapshots, rng, self.large_scale)
        else:
            self.scatterers = self.sim._scatterers(*a, self.snapshots, rng, self.clusters)
        self._rng = self._rng[:i + 1] + [rng]

    def channel(self, max_chunk: int = 4_000_000) -> Channel:
        """Channel of this link along its snapshots."""
        self._need("scatterers")
        ch = self.sim._coefficients(self.tx, self.rx, self.snapshots, copy.deepcopy(self._rng[3]),
                                    self.large_scale, self.clusters, self.scatterers, max_chunk,
                                    ground=self.ground)
        idx = self.snapshots
        ch.segments = [dict(start=int(idx[0]), stop=int(idx[-1]) + 1, state=ch.state, lsp=ch.lsp,
                            weight=np.ones(idx.size), scenario=self.sim.scenario.name)]
        return ch

    # ------------------------------------------------- one stage from the next
    def clusters_from_scatterers(self):
        """Recompute the ray delays and angles from the scatterer positions, after these
        were moved. Every path is then as long as its polyline through the scatterers."""
        self._need("scatterers")
        g, cl, p, t = self.scatterers, self.clusters, self.rx_position, self.tx_position
        g.length = None
        shape = cl.aod.shape
        zoa, aoa = angles_of(g.last_bounce - p)
        zod, aod = angles_of(g.first_bounce - t)
        for name, v in (("aoa", aoa), ("zoa", zoa), ("aod", aod), ("zod", zod)):
            setattr(cl, name, np.rad2deg(v).reshape(shape))
        d0 = np.linalg.norm(t - p)
        cl.ray_delays = ((g.path_length(p, t) - d0) / SPEED_OF_LIGHT).reshape(shape)
        cl.delays = cl.ray_delays.min(axis=1)

    def scatterers_from_clusters(self):
        """Place the scatterers again after the delays or angles of the clusters were changed."""
        self._need("clusters")
        self._run("scatterers")

    def lsp_from_clusters(self) -> dict:
        """Recompute the delay and angular spreads, K-factor and XPR from the clusters and
        write them to :attr:`lsp`."""
        self._need("clusters")
        cl, los = self.clusters, _los_angles(self.tx_position - self.rx_position)
        f_los, f_nlos = _ricean_split(cl.k_factor)
        p = cl.ray_powers().ravel() * f_nlos
        w = np.concatenate([[f_los], p])
        lsp = self.lsp
        lsp["DS"] = float(rms_delay_spread(np.concatenate([[0.0], cl.ray_delays.ravel()]), w))
        for name, key in (("ASA", "aoa"), ("ASD", "aod"), ("ZSA", "zoa"), ("ZSD", "zod")):
            a = np.concatenate([[float(np.ravel(los[key])[0])], getattr(cl, key).ravel()])
            lsp[name] = float(circular_angle_spread(a, w))
        lsp["K"] = float(10 * np.log10(cl.k_factor)) if cl.k_factor > 0 else -np.inf
        if p.sum() > 0:
            lsp["XPR"] = float(10 * np.log10(p @ cl.xpr.ravel() / p.sum()))
        return lsp


class Builder:
    """Links of one or more transmitters and receivers with editable parameters.

    Parameters
    ----------
    sim: the :class:`~propagon.simulation.Simulation` (scenario, carrier, options).
    tx, rx: a transmitter/receiver or a list of them; every pair is a link.
    pairs: optional list of ``(i_tx, i_rx)`` to build only some links.
    segment_length, overlap, transition: as in :meth:`Simulation.run`.

    Example::

        b = pg.Builder(sim, tx, rx)
        b.generate("large_scale")
        b[0].lsp["DS"] = 100e-9          # the clusters will follow this delay spread
        b.add_clusters([[40, 25, 12]], power_db=-6)
        ch = b.channels()[0][0]
    """

    def __init__(self, sim: Simulation, tx, rx, pairs=None, segment_length: float | None = 20.0,
                 overlap: float = 0.5, transition: str = "crossfade"):
        self.sim = sim
        self.tx = list(tx) if isinstance(tx, (list, tuple)) else [tx]
        self.rx = list(rx) if isinstance(rx, (list, tuple)) else [rx]
        self.transition = transition
        self.pairs = [(i, j) for j in range(len(self.rx)) for i in range(len(self.tx))] \
            if pairs is None else [(int(i), int(j)) for i, j in pairs]
        self._links = {}
        for i, j in self.pairs:
            t, r = self.tx[i], self.rx[j]
            rows = []
            for k, p in enumerate(sim._plan(t, r, segment_length, overlap)):
                rng = sim._link_rng(t, r) if k == 0 else sim._segment_rng(t, r, k)
                rows.append(Link(t, r, sim._segment_sim(p["scenario"]), p["idx"], k, p["state"],
                                 plan=p, _rng=[rng]))
            self._links[i, j] = rows

    # ------------------------------------------------------------ access
    @property
    def links(self) -> list:
        """All links, receiver by receiver, transmitter by transmitter, segment by segment."""
        return [x for p in self.pairs for x in self._links[p]]

    def __len__(self):
        return sum(len(v) for v in self._links.values())

    def __iter__(self):
        return iter(self.links)

    def __getitem__(self, i) -> Link:
        return self.links[i]

    def __repr__(self):
        return (f"<Builder {self.sim.scenario.name}, {len(self.tx)} tx, {len(self.rx)} rx, "
                f"{len(self)} links, stage {self.stage!r}>")

    @property
    def stage(self) -> str:
        """Last stage that every link has, or ``"empty"``."""
        done = "empty"
        for s in STAGES:
            if any(getattr(x, s) is None for x in self.links):
                break
            done = s
        return done

    @property
    def dual_mobility(self) -> np.ndarray:
        """Whether both ends move, per link."""
        return np.array([x.moves_at_both_ends for x in self.links])

    def values(self, name: str) -> np.ndarray:
        """One large-scale parameter of all links, e.g. ``values("DS")``."""
        return np.array([x.lsp.get(name, np.nan) for x in self.links], dtype=float)

    def set_values(self, name: str, values):
        """Set one large-scale parameter of all links (scalar or one value per link).

        ``"SF"`` also changes the loss. The clusters are generated again from the new values
        the next time they are needed."""
        v = np.broadcast_to(np.asarray(values, dtype=float), (len(self),))
        for x, y in zip(self.links, v):
            if name == "SF":
                x.large_scale["loss_db"] = x.large_scale["loss_db"] - (y - x.lsp["SF"])
            x.lsp[name] = float(y)
        if name != "SF":
            self.discard("clusters")

    # ------------------------------------------------------------ stages
    def generate(self, stage: str = "scatterers", redo: bool = False) -> "Builder":
        """Generate the parameters up to ``stage``. Stages that exist are kept as
        they are, with any changes made to them; ``redo=True`` draws all of them again."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        if redo:
            self.discard("large_scale")
        for x in self.links:
            for s in STAGES[:STAGES.index(stage) + 1]:
                if getattr(x, s) is None:
                    x._run(s)
        return self

    def discard(self, stage: str) -> "Builder":
        """Drop ``stage`` and the ones after it."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        for x in self.links:
            for s in STAGES[STAGES.index(stage):]:
                setattr(x, s, None)
        return self

    def copy(self) -> "Builder":
        """Independent copy of the parameters (antennas, tracks and random fields are shared)."""
        new = copy.copy(self)
        new.pairs = list(self.pairs)
        new._links = {p: [_copy_link(x) for x in v] for p, v in self._links.items()}
        return new

    def split(self, by: str = "tx") -> list:
        """One builder per transmitter (``"tx"``) or per receiver (``"rx"``). They
        share the links with this builder."""
        if by not in ("tx", "rx"):
            raise ValueError("by must be 'tx' or 'rx'")
        k = 0 if by == "tx" else 1
        out = []
        for n in range(len(self.tx if by == "tx" else self.rx)):
            pairs = [p for p in self.pairs if p[k] == n]
            if pairs:
                new = copy.copy(self)
                new.pairs, new._links = pairs, {p: self._links[p] for p in pairs}
                out.append(new)
        return out

    def with_arrays(self, tx=None, rx=None) -> "Builder":
        """Copy of this builder with other antennas and the same propagation paths.
        ``tx``/``rx``: an antenna array for all terminals of that side."""
        new = self.copy()
        for x in new.links:
            if tx is not None:
                x.tx = dataclasses.replace(x.tx, array=tx)
            if rx is not None:
                x.rx = dataclasses.replace(x.rx, array=rx)
        return new

    # ------------------------------------------------------------ paths
    def add_paths(self, scenario) -> "Builder":
        """Add the paths of another scenario to every link.

        Both sets of scattered paths are kept, with the power each scenario gives them.
        There is only one direct path and one ground reflection:

        ==================  =====================  ================================
        existing link       added paths            direct path of the result
        ==================  =====================  ================================
        none                any                    the added one
        NLOS                NLOS                   none
        LOS                 NLOS                   unchanged
        NLOS                LOS                    the added one
        LOS                 LOS                    replaced by the added one
        any                 LOS with ground path   direct and ground path both replaced
        LOS, ground path    LOS without            replaced, ground path removed
        ==================  =====================  ================================

        ``scenario`` is a name such as ``"UMi_LOS"`` (the suffix forces the state), a
        scenario object, or a :class:`Simulation` with the same carrier. The large-scale
        parameters of the links are updated to the combined channel.
        """
        sim, state = self.sim, None
        if isinstance(scenario, Simulation):
            sim = scenario
            if sim.fc != self.sim.fc:
                raise ValueError("the added paths need the same carrier frequency")
        else:
            if isinstance(scenario, str) and scenario.endswith(("_LOS", "_NLOS")) and \
                    not _is_scenario(scenario):
                scenario, state = scenario.rsplit("_", 1)
            sim = self.sim._segment_sim(scenario)
        for x in self.links:
            new = Link(x.tx, x.rx, sim, x.snapshots, x.segment, state or x.state, plan=x.plan,
                       _rng=[np.random.default_rng(x._rng[0].integers(2 ** 63))
                             if x.large_scale is not None else x._rng[0]])
            for s in STAGES:
                new._run(s)
            if x.large_scale is None:
                x.large_scale, x.clusters, x.scatterers = (new.large_scale, new.clusters,
                                                           new.scatterers)
                x.sim, x._rng = sim, new._rng
                continue
            for s in STAGES[1:]:
                if getattr(x, s) is None:
                    x._run(s)
            _join(x, new)
        return self

    def add_clusters(self, positions, power_db=0.0, position_reference: str = "absolute",
                     power_reference: str = "freespace", radius: float = 0.0, n_rays: int = 20,
                     xpr_db=None, links=None, seed: int = 0) -> "Builder":
        """Add clusters at chosen places (semi-deterministic clusters, single bounce).

        Parameters
        ----------
        positions: ``(C, 3)`` cluster centres [m], relative to ``position_reference``.
        power_db: received power of each cluster [dB] relative to ``power_reference``.
        position_reference: ``"absolute"`` (all links see the same clusters); ``"rx"`` or
            ``"tx"`` (offset from the terminal), with ``"-heading"`` (offset turned with the
            terminal's heading) or ``"-full"`` (turned with its full orientation);
            ``"los-from-rx"`` or ``"los-from-tx"`` (x along the direct line from that
            terminal to the other, z upwards).
        power_reference: ``"freespace"`` (the free-space power of the direct distance),
            ``"absolute"`` (the transmit power, so ``power_db`` is a path gain) or ``"pathloss"``
            (the power the scenario gives the link, with shadowing).
        radius: the rays scatter from points spread uniformly inside a sphere of this radius.
        xpr_db: cross-polarisation ratio; default drawn from the scenario.
        links: indices of the links to change (default all).
        """
        if position_reference not in POSITION_REFERENCES:
            raise ValueError(f"position_reference must be one of {POSITION_REFERENCES}")
        if power_reference not in POWER_REFERENCES:
            raise ValueError(f"power_reference must be one of {POWER_REFERENCES}")
        pos = np.atleast_2d(np.asarray(positions, dtype=float))
        if pos.shape[1] != 3:
            raise ValueError("positions must have shape (C, 3)")
        C, M = len(pos), int(n_rays)
        p_db = np.broadcast_to(np.asarray(power_db, dtype=float), (C,))
        self.generate("scatterers")
        chosen = self.links if links is None else [self.links[i] for i in np.atleast_1d(links)]
        cloud = np.random.default_rng([int(seed), 1])      # the same cloud for every link
        v = cloud.standard_normal((C, M, 3))
        v *= (radius * cloud.random((C, M, 1)) ** (1 / 3)
              / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12))
        for x in chosen:
            rng = np.random.default_rng([int(seed), 2, int(x._rng[0].integers(2 ** 31))])
            p, t = x.rx_position, x.tx_position
            pts = (_place(x, pos, position_reference)[:, None] + v).reshape(-1, 3)
            d_los = np.linalg.norm(t - p)
            length = np.linalg.norm(pts - p, axis=1) + np.linalg.norm(pts - t, axis=1)
            zoa, aoa = angles_of(pts - p)
            zod, aod = angles_of(pts - t)
            par = x.large_scale["params"]
            xp = rng.normal(par.xpr_mu, par.xpr_sigma, (C, M)) if xpr_db is None else \
                np.broadcast_to(np.asarray(xpr_db, dtype=float).reshape(-1, 1), (C, M))
            tau = ((length - d_los) / SPEED_OF_LIGHT).reshape(C, M)
            deg = [np.rad2deg(a).reshape(C, M) for a in (aod, aoa, zod, zoa)]
            cl = ClusterSet(delays=tau.min(axis=1), powers=np.ones(C) / C, ray_delays=tau,
                            ray_group=np.repeat(np.arange(C)[:, None], M, axis=1), aod=deg[0],
                            aoa=deg[1], zod=deg[2], zoa=deg[3], xpr=10 ** (xp / 10),
                            phases=rng.uniform(-np.pi, np.pi, (C, M, 4)), k_factor=0.0, n_paths=C)
            if power_reference == "freespace":
                ref = -20 * np.log10(4 * np.pi * max(d_los, 1e-3) * x.sim.fc / SPEED_OF_LIGHT)
            elif power_reference == "absolute":
                ref = 0.0
            else:
                ref = -float(np.ravel(x.large_scale["loss_db"])[0])
            _append(x, cl, Scatterers(pts, pts.copy(), length), 10 ** ((p_db + ref) / 10))
        return self

    # ------------------------------------------------------------ channels
    def channels(self, max_chunk: int = 4_000_000) -> list:
        """Channels ``result[i_rx][i_tx]`` (``None`` for pairs without a link), with the
        segments of long tracks merged."""
        self.generate("scatterers")
        out = [[None] * len(self.tx) for _ in self.rx]
        for (i, j) in self.pairs:
            rows = self._links[i, j]
            chs = [x.channel(max_chunk) for x in rows]
            if len(chs) == 1:
                out[j][i] = chs[0]
                continue
            t, r = self.tx[i], self.rx[j]
            ch = _merge(chs, [x.plan for x in rows], 0, r.track.n_snapshots, self.transition,
                        self.sim._pair_seed(t, r))
            ch.times, ch.rx_positions, ch.tx_position = r.track.times, r.track.positions, t.position
            out[j][i] = ch
        return out


# --------------------------------------------------------------------------- #
def _is_scenario(name) -> bool:
    from .scenarios import get_scenario
    try:
        get_scenario(name)
    except (KeyError, ValueError):
        return False
    return True


def _copy_link(x: Link) -> Link:
    new = copy.copy(x)
    if x.large_scale is not None:
        new.large_scale = dict(x.large_scale, lsp=dict(x.large_scale["lsp"]),
                               loss_db=np.array(x.large_scale["loss_db"], dtype=float))
    new.clusters, new.scatterers = copy.deepcopy(x.clusters), copy.deepcopy(x.scatterers)
    new._rng = copy.deepcopy(x._rng)
    return new


def _place(x: Link, pos, ref: str) -> np.ndarray:
    """Global positions of points given relative to one of POSITION_REFERENCES."""
    if ref == "absolute":
        return pos
    p, t = x.rx_position, x.tx_position
    if ref.startswith("los"):
        origin, other = (p, t) if ref == "los-from-rx" else (t, p)
        e_x = (other - origin) / max(np.linalg.norm(other - origin), 1e-12)
        e_y = np.cross([0.0, 0.0, 1.0], e_x)
        if np.linalg.norm(e_y) < 1e-9:       # one terminal straight above the other
            e_y = np.array([0.0, 1.0, 0.0])
        e_y /= np.linalg.norm(e_y)
        return origin + pos @ np.stack([e_x, e_y, np.cross(e_x, e_y)])
    i = x.snapshots[0]
    if ref.startswith("rx"):
        origin, ori = p, np.asarray(x.rx.track.orientations[i], dtype=float)
    else:
        origin, ori = t, np.asarray(x.tx.orientations(x.rx.track.n_snapshots)[i], dtype=float)
    if ref.endswith("-heading"):
        ori = np.array([ori[0], 0.0, 0.0])
    elif not ref.endswith("-full"):
        return origin + pos
    return origin + pos @ rotation_matrix(*ori).T


def _jones(cl: ClusterSet) -> np.ndarray:
    if cl.jones is not None:
        return cl.jones
    j = np.exp(1j * cl.phases)
    ik = 1.0 / np.sqrt(cl.xpr)
    j[..., 1] *= ik
    j[..., 2] *= ik
    return j


def _widen(cl: ClusterSet, geo: Scatterers, M: int, x: Link):
    """Give every cluster ``M`` rays by padding with rays that carry no power and
    belong to no path (group -1)."""
    N, M0 = cl.aod.shape
    w = np.full((N, M0), 1.0 / M0) if cl.ray_weights is None else cl.ray_weights
    if M == M0:
        return dataclasses.replace(cl, ray_weights=w), geo
    sel = np.arange(M) % M0
    pad = np.arange(M) >= M0
    f = {k: getattr(cl, k)[:, sel] for k in ("ray_delays", "aod", "aoa", "zod", "zoa", "xpr",
                                             "phases")}
    f["ray_group"] = np.where(pad, -1, cl.ray_group[:, sel])
    f["ray_weights"] = np.where(pad, 0.0, w[:, sel])
    for k in ("eta", "jones"):
        f[k] = None if getattr(cl, k) is None else getattr(cl, k)[:, sel]
    rays = (np.arange(N)[:, None] * M0 + sel[None]).ravel()
    length = geo.path_length(x.rx_position, x.tx_position)[rays]
    return dataclasses.replace(cl, **f), Scatterers(geo.last_bounce[rays], geo.first_bounce[rays],
                                                    length)


def _append(x: Link, cl: ClusterSet, geo: Scatterers, gains, k_gain=None):
    """Append clusters whose received powers are ``gains`` (linear path gains) to a link.
    ``k_gain`` replaces the power of the direct path."""
    old, ls = x.clusters, x.large_scale
    g = 10 ** (-float(np.ravel(ls["loss_db"])[0]) / 10)
    f_los, f_nlos = _ricean_split(old.k_factor)
    direct = g * f_los if k_gain is None else k_gain
    p = np.concatenate([old.powers * g * f_nlos, np.asarray(gains, dtype=float)])
    scattered = p.sum()
    M = max(old.aod.shape[1], cl.aod.shape[1])
    a, ga = _widen(old, x.scatterers, M, x)
    b, gb = _widen(cl, geo, M, x)
    f = {k: np.concatenate([getattr(a, k), getattr(b, k)])
         for k in ("delays", "ray_delays", "aod", "aoa", "zod", "zoa", "xpr", "phases",
                   "ray_weights")}
    f["ray_group"] = np.concatenate([a.ray_group, np.where(b.ray_group < 0, -1,
                                                           b.ray_group + old.n_paths)])
    if a.jones is not None or b.jones is not None:
        f["jones"] = np.concatenate([_jones(a), _jones(b)])
    if a.eta is not None or b.eta is not None:
        f["eta"] = np.concatenate([np.ones(c.phases.shape) if c.eta is None else c.eta
                                   for c in (a, b)])
    x.clusters = ClusterSet(powers=p / scattered, k_factor=float(direct / scattered),
                            n_paths=old.n_paths + cl.n_paths, **f)
    x.scatterers = Scatterers(*(np.concatenate([getattr(ga, k), getattr(gb, k)])
                                if k != "length" else
                                np.concatenate([ga.path_length(x.rx_position, x.tx_position),
                                                gb.path_length(x.rx_position, x.tx_position)])
                                for k in ("last_bounce", "first_bounce", "length")))
    ls["loss_db"] = np.asarray(ls["loss_db"], dtype=float) - 10 * np.log10((direct + scattered) / g)
    x.lsp_from_clusters()


def _join(x: Link, new: Link):
    """Combine the paths of two links between the same terminals (:meth:`Builder.add_paths`)."""
    g = 10 ** (-float(np.ravel(new.large_scale["loss_db"])[0]) / 10)
    f_los, f_nlos = _ricean_split(new.clusters.k_factor)
    takes = new.clusters.k_factor > 0
    if takes:
        x.ground = new.ground if new.ground != "auto" else \
            new.sim._ground_permittivity(x.tx, x.rx, x.rx_position, x.tx_position)
        x.large_scale["state"] = new.large_scale["state"]
        x.large_scale["los"] = new.large_scale["los"]
        x.large_scale["k_db"] = new.large_scale.get("k_db")
    elif x.ground == "auto" and x.clusters.k_factor > 0:
        x.ground = x.sim._ground_permittivity(x.tx, x.rx, x.rx_position, x.tx_position)
    _append(x, new.clusters, new.scatterers, new.clusters.powers * g * f_nlos,
            k_gain=g * f_los if takes else None)


