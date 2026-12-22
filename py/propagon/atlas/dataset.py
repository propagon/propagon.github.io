"""Dataset tools (2.12): sample, filter, merge, move and inspect generated channels.

A :class:`Dataset` comes from :func:`propagon.atlas.generate`. It keeps the
channels ``H``, the device positions, per-link summaries (line of sight, path
count, path gain, delay spread, strongest-path angles) and the paths behind
them, so filters on paths recompute the channels exactly.

* user selection: :meth:`Dataset.select`, :meth:`~Dataset.sample` (uniform,
  random, or weighted by power), :meth:`~Dataset.grid` (rows, columns,
  steps of the grid), :meth:`~Dataset.within` (coordinate limits),
  :meth:`~Dataset.active` (links with paths), :meth:`~Dataset.along` (points
  near a route), :meth:`~Dataset.coverage` (above a power or SNR);
* path filters: :meth:`~Dataset.filter_paths` (kind, number of interactions,
  power, field of view at the transmitter or the receiver);
* motion: :meth:`~Dataset.with_velocity` (Doppler from transmitter and
  receiver velocities on any scenario), :meth:`~Dataset.time_series`
  (channels at several instants);
* :func:`merge` (datasets of the same scenario and parameters, or any with
  the same channel shape), :meth:`~Dataset.stats`, plots, :meth:`~Dataset.save`,
  :func:`load_dataset`, :meth:`~Dataset.to_torch`.
"""
from __future__ import annotations

import copy
import json
import warnings
from types import SimpleNamespace

import numpy as np

from ..geometry import SPEED_OF_LIGHT

_PER_LINK = ("los", "n_paths", "gain_db", "delay_spread", "first_delay", "aod", "zod", "aoa", "zoa")


class Dataset:
    """Generated channels of selected links of a scenario.

    Attributes
    ----------
    H : ``(n_tx, n_rx, U, S, K)`` channels (``None`` for ``kind = "paths"``).
    tx_positions, rx_positions : ``(n_tx, 3)``, ``(n_rx, 3)``.
    tx_index, rx_index : indices into the scenario's device sets.
    los, n_paths, gain_db, delay_spread, first_delay : ``(n_tx, n_rx)``.
    aod, zod, aoa, zoa : angles (deg) of the strongest path, ``(n_tx, n_rx)``.
    paths : flat path arrays of the links (``offsets`` over ``n_tx * n_rx``).
    params : the generator parameters; fc : carrier (Hz); freqs : subcarrier offsets.
    """

    def __init__(self):
        self.H = None
        self.freqs = None
        self.paths: dict = {}
        self.params: dict = {}
        self.times = None
        self.tx_velocities = None
        self.rx_velocities = None

    # ---------------------------------------------------------------- making
    @classmethod
    def _from_selection(cls, name, sha, params, tx_set, rx_set, fc, ti, ri, tx, rx, flat, max_elements):
        from .generator import _orientations, compute_channels
        ds = cls()
        ds.scenario, ds.scenario_sha256, ds.params = name, sha, params
        ds.tx_set, ds.rx_set, ds.fc = tx_set, rx_set, float(fc)
        ds.tx_index, ds.rx_index = np.asarray(ti), np.asarray(ri)
        ds.tx_positions, ds.rx_positions = tx.positions[ti].copy(), rx.positions[ri].copy()
        ds.tx_orientations = _orientations(params["tx_array"].get("orientation"), tx, rx, ti)
        ds.rx_orientations = _orientations(params["rx_array"].get("orientation"), rx, tx, ri)
        ds.tx_velocities, ds.rx_velocities = tx.velocities[ti].copy(), rx.velocities[ri].copy()
        ds._traced_tx_velocities, ds._traced_rx_velocities = ds.tx_velocities.copy(), ds.rx_velocities.copy()
        g = rx.grid
        ds.grid = None
        if g is not None and g.get("index") is not None:
            ds.grid = dict(shape=list(g["shape"]), x=list(g["x"]), y=list(g["y"]),
                           cell=np.asarray(g["index"])[ri].copy())
        ds.paths = flat
        ds._summaries()
        compute_channels(ds, max_elements)
        return ds

    def _summaries(self):
        f = self.paths
        n = self.n_tx * self.n_rx
        off = f["offsets"]
        cnt = np.diff(off)
        lnk = np.repeat(np.arange(n), cnt)
        g = 0.5 * np.sum(np.abs(f["a"]) ** 2, axis=(1, 2)) if len(lnk) else np.zeros(0)
        tot = np.bincount(lnk, g, minlength=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            m1 = np.bincount(lnk, g * f["delay"], minlength=n) / tot
            m2 = np.bincount(lnk, g * f["delay"] ** 2, minlength=n) / tot
            ds = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
            gdb = 10 * np.log10(tot)
        first = np.full(n, np.nan)
        if len(lnk):
            fd = np.full(n, np.inf)
            np.minimum.at(fd, lnk, f["delay"])
            first = np.where(np.isfinite(fd), fd, np.nan)
        los = np.zeros(n, bool)
        if len(lnk):
            np.logical_or.at(los, lnk, f["kind"] == 0)
        # strongest path of every link
        best = np.full(n, -1)
        if len(lnk):
            order = np.lexsort((-g, lnk))
            starts = np.r_[0, np.cumsum(cnt)[:-1]]
            has = cnt > 0
            best[has] = order[starts[has]]
        ang = {}
        for nm, d in (("aod", "dod"), ("aoa", "doa")):
            v = np.full((n, 3), np.nan)
            v[best >= 0] = f[d][best[best >= 0]]
            ang[nm] = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
            ang["z" + nm[1:]] = np.degrees(np.arccos(np.clip(v[:, 2], -1, 1)))
        shp = (self.n_tx, self.n_rx)
        self.los, self.n_paths = los.reshape(shp), cnt.reshape(shp)
        self.gain_db = np.where(cnt > 0, gdb, -np.inf).reshape(shp)
        self.delay_spread = np.where(cnt > 0, ds, np.nan).reshape(shp)
        self.first_delay = first.reshape(shp)
        for k in ("aod", "zod", "aoa", "zoa"):
            setattr(self, k, ang[k].reshape(shp))

    @property
    def n_tx(self):
        return len(self.tx_index)

    @property
    def n_rx(self):
        return len(self.rx_index)

    def __len__(self):
        return self.n_rx

    def __repr__(self):
        shp = None if self.H is None else tuple(self.H.shape)
        return (f"Dataset({self.scenario!r}, {self.tx_set}->{self.rx_set} at {self.fc / 1e9:g} GHz, "
                f"{self.n_tx} tx x {self.n_rx} rx, H {shp})")

    def _recompute(self):
        from .generator import compute_channels
        self._summaries()
        compute_channels(self)
        if self.times is not None:
            self.H = self.time_series(self.times).H
        return self

    # ---------------------------------------------------------------- users
    def _link_rows(self, t_sel, r_sel):
        off = self.paths["offsets"]
        n_rx = self.n_rx
        links = (np.asarray(t_sel)[:, None] * n_rx + np.asarray(r_sel)[None]).ravel()
        lo, hi = off[links], off[links + 1]
        rows = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(lo) else np.zeros(0, int)
        return rows, np.r_[0, np.cumsum(hi - lo)].astype(np.intp)

    def select(self, rx=None, tx=None) -> Dataset:
        """A new dataset with receivers ``rx`` and transmitters ``tx`` (indices
        or boolean masks into this dataset)."""
        r = np.arange(self.n_rx) if rx is None else np.asarray(rx)
        t = np.arange(self.n_tx) if tx is None else np.asarray(tx)
        r = np.nonzero(r)[0] if r.dtype == bool else r.astype(int)
        t = np.nonzero(t)[0] if t.dtype == bool else t.astype(int)
        out = copy.copy(self)
        rows, offs = self._link_rows(t, r)
        out.paths = {k: v[rows] for k, v in self.paths.items() if k != "offsets"}
        out.paths["offsets"] = offs
        out.tx_index, out.rx_index = self.tx_index[t], self.rx_index[r]
        for k in ("tx_positions", "tx_orientations", "tx_velocities", "_traced_tx_velocities"):
            if hasattr(self, k):
                setattr(out, k, getattr(self, k)[t])
        for k in ("rx_positions", "rx_orientations", "rx_velocities", "_traced_rx_velocities"):
            if hasattr(self, k):
                setattr(out, k, getattr(self, k)[r])
        for k in _PER_LINK:
            setattr(out, k, getattr(self, k)[np.ix_(t, r)])
        if self.H is not None:                     # a time series has the instants in front
            out.H = self.H[np.ix_(t, r)] if self.times is None else self.H[:, t[:, None], r]
        if self.grid is not None:
            out.grid = dict(self.grid, cell=self.grid["cell"][r])
        return out

    def sample(self, n: int, method: str = "uniform", seed: int = 0, weight: str | None = None) -> Dataset:
        """``n`` receivers: ``"uniform"`` (evenly spaced in index), ``"random"``
        (without replacement), or random with probability proportional to the
        best link's path gain (``weight="power"``) or to line of sight
        (``weight="los"``)."""
        n = min(int(n), self.n_rx)
        if method == "uniform" and weight is None:
            return self.select(np.unique(np.linspace(0, self.n_rx - 1, n).round().astype(int)))
        rng = np.random.default_rng(seed)
        p = None
        if weight == "power":
            g = np.max(self.gain_db, axis=0)
            w = np.where(np.isfinite(g), 10 ** (g / 10), 0.0)
            p = w / w.sum() if w.sum() > 0 else None
        elif weight == "los":
            w = self.los.any(0).astype(float)
            p = w / w.sum() if w.sum() > 0 else None
        k = min(n, int(np.count_nonzero(p)) if p is not None else n)
        return self.select(np.sort(rng.choice(self.n_rx, k, replace=False, p=p)))

    def grid_rc(self):
        """Row and column of every receiver on its grid (``None`` if not a grid)."""
        if self.grid is None:
            return None
        ny, nx = self.grid["shape"]
        return np.divmod(self.grid["cell"], nx)

    def grid_select(self, rows=None, cols=None, step: int = 1) -> Dataset:
        """Receivers on the given grid ``rows`` / ``cols`` (indices or slices),
        every ``step``-th row and column."""
        rc = self.grid_rc()
        if rc is None:
            raise ValueError("these receivers are not on a grid")
        r, c = rc
        ny, nx = self.grid["shape"]
        m = (r % step == 0) & (c % step == 0)
        if rows is not None:
            m &= np.isin(r, np.arange(ny)[rows] if isinstance(rows, slice) else np.atleast_1d(rows))
        if cols is not None:
            m &= np.isin(c, np.arange(nx)[cols] if isinstance(cols, slice) else np.atleast_1d(cols))
        return self.select(m)

    def within(self, x=None, y=None, z=None) -> Dataset:
        """Receivers with coordinates inside the given ``(min, max)`` limits."""
        m = np.ones(self.n_rx, bool)
        for k, lim in enumerate((x, y, z)):
            if lim is not None:
                m &= (self.rx_positions[:, k] >= lim[0]) & (self.rx_positions[:, k] <= lim[1])
        return self.select(m)

    def active(self, min_paths: int = 1) -> Dataset:
        """Receivers with at least ``min_paths`` paths from some transmitter."""
        return self.select(self.n_paths.max(0) >= min_paths)

    def coverage(self, min_gain_db: float | None = None, min_snr_db: float | None = None,
                 tx_power_dbm: float = 30.0, noise_dbm: float = -94.0) -> Dataset:
        """Receivers whose best link has path gain >= ``min_gain_db`` or SNR >=
        ``min_snr_db`` (with ``tx_power_dbm`` and ``noise_dbm``)."""
        g = np.max(self.gain_db, axis=0)
        m = np.ones(self.n_rx, bool)
        if min_gain_db is not None:
            m &= g >= min_gain_db
        if min_snr_db is not None:
            m &= tx_power_dbm + g - noise_dbm >= min_snr_db
        return self.select(m)

    def along(self, route, width: float = 2.5) -> Dataset:
        """Receivers within ``width`` metres of the polyline ``route`` (K, 2|3),
        ordered along it."""
        R = np.asarray(route, float)[:, :2]
        P = self.rx_positions[:, :2]
        best_d = np.full(len(P), np.inf)
        best_s = np.zeros(len(P))
        s0 = 0.0
        for a, b in zip(R[:-1], R[1:]):
            ab = b - a
            L = float(np.linalg.norm(ab))
            t = np.clip(((P - a) @ ab) / max(L * L, 1e-12), 0, 1)
            d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
            better = d < best_d
            best_d[better], best_s[better] = d[better], s0 + t[better] * L
            s0 += L
        idx = np.nonzero(best_d <= width)[0]
        return self.select(idx[np.argsort(best_s[idx], kind="stable")])

    # ---------------------------------------------------------------- paths
    def filter_paths(self, kinds=None, max_order=None, min_power_db=None, max_paths=None, tx_fov=None,
                     rx_fov=None) -> Dataset:
        """Keep only some paths and recompute the channels. ``kinds``: names
        (``"LOS"``, ``"reflection"``, ``"diffraction"``, ``"scattering"``) or
        codes; ``max_order``: interactions; ``min_power_db``: path gain;
        ``max_paths``: strongest per link; ``tx_fov`` / ``rx_fov``: ``[azimuth
        centre, azimuth width, elevation centre, elevation width]`` degrees."""
        from .generator import path_mask
        spec = dict(kinds=kinds, max_order=max_order, min_power_db=min_power_db, tx_fov=tx_fov, rx_fov=rx_fov)
        f = self.paths
        n = self.n_tx * self.n_rx
        lnk = np.repeat(np.arange(n), np.diff(f["offsets"]))
        keep = path_mask(f, spec)
        if max_paths is not None:
            g = np.where(keep, 0.5 * np.sum(np.abs(f["a"]) ** 2, axis=(1, 2)), -1)
            order = np.lexsort((-g, lnk))
            starts = np.r_[0, np.cumsum(np.bincount(lnk, minlength=n))[:-1]]
            rank = np.empty(len(order), int)
            rank[order] = np.arange(len(order)) - starts[lnk[order]]
            keep &= rank < int(max_paths)
        out = copy.copy(self)
        out.params = copy.deepcopy(self.params)
        out.params["paths"].update({k: v for k, v in spec.items() if v is not None})
        if max_paths is not None:
            out.params["paths"]["max_paths"] = max_paths
        out.paths = {k: v[keep] for k, v in f.items() if k != "offsets"}
        out.paths["offsets"] = np.r_[0, np.cumsum(np.bincount(lnk[keep], minlength=n))].astype(np.intp)
        return out._recompute()

    def with_params(self, **sections) -> Dataset:
        """The same links with other generator parameters (arrays with their
        ``orientation``, OFDM, output). ``"toward_center"`` points at the centre of this
        dataset's devices at the other end."""
        from .generator import _orientations, merge_section
        out = copy.copy(self)
        out.params = copy.deepcopy(self.params)
        for sec, vals in sections.items():
            merge_section(out.params, sec, vals)
        for end, other in (("tx", "rx"), ("rx", "tx")):
            vals = sections.get(end + "_array", {})
            if "orientation" not in vals:
                continue
            spec = vals["orientation"]
            if spec is None or isinstance(spec, str) and spec == "stored":
                raise ValueError("this dataset does not hold the stored orientations: generate it again")
            ends = {k: SimpleNamespace(positions=getattr(self, k + "_positions")) for k in ("tx", "rx")}
            n = len(ends[end].positions)
            setattr(out, end + "_orientations", _orientations(spec, ends[end], ends[other], np.arange(n)))
        return out._recompute()

    # ---------------------------------------------------------------- motion
    def doppler(self) -> np.ndarray:
        """Doppler shift (Hz) of every path from the stored path Doppler
        (moving objects of the scene) plus the transmitter and receiver
        velocities: ``f_D += (v_rx . doa + v_tx . dod) / lambda``."""
        f = self.paths
        n = self.n_tx * self.n_rx
        lnk = np.repeat(np.arange(n), np.diff(f["offsets"]))
        t_of, r_of = lnk // self.n_rx, lnk % self.n_rx
        lam = SPEED_OF_LIGHT / self.fc
        fd = f["doppler"].astype(float).copy()
        # the stored Doppler already holds the velocities the scenario was traced with
        dv_rx = self.rx_velocities - getattr(self, "_traced_rx_velocities", 0 * self.rx_velocities)
        dv_tx = self.tx_velocities - getattr(self, "_traced_tx_velocities", 0 * self.tx_velocities)
        fd += (np.sum(dv_rx[r_of] * f["doa"], 1) + np.sum(dv_tx[t_of] * f["dod"], 1)) / lam
        return fd

    def with_velocity(self, rx_velocity=None, tx_velocity=None) -> Dataset:
        """Give the receivers and/or transmitters velocities (m/s, ``(3,)`` or
        one per device). Doppler then follows from the path directions on any
        scenario, also one traced without motion."""
        out = copy.copy(self)
        if rx_velocity is not None:
            out.rx_velocities = np.broadcast_to(np.asarray(rx_velocity, float), (self.n_rx, 3)).copy()
        if tx_velocity is not None:
            out.tx_velocities = np.broadcast_to(np.asarray(tx_velocity, float), (self.n_tx, 3)).copy()
        return out if self.times is None else out.time_series(self.times)

    def time_series(self, times) -> Dataset:
        """Channels at the instants ``times`` (s): each path turns by its Doppler
        shift and its delay changes by ``-f_D t / f_c`` (first order, exact over
        short times). ``H`` becomes ``(T, n_tx, n_rx, U, S, K)``."""
        from .generator import make_array, path_channels, subcarrier_offsets
        t = np.atleast_1d(np.asarray(times, float))
        p = self.params
        if p["output"]["kind"] != "ofdm":
            raise ValueError("time_series needs output kind 'ofdm'")
        fc = self.fc
        tx_arr, rx_arr = make_array(p["tx_array"], fc), make_array(p["rx_array"], fc)
        f = subcarrier_offsets(p["ofdm"])
        n = self.n_tx * self.n_rx
        off = self.paths["offsets"]
        lnk = np.repeat(np.arange(n), np.diff(off))
        t_of, r_of = lnk // self.n_rx, lnk % self.n_rx
        rows = np.arange(off[-1])
        G = path_channels(self.paths, rows, tx_arr, rx_arr, self.tx_orientations[t_of], self.rx_orientations[r_of], fc)
        tau = self.paths["delay"]
        if p["ofdm"].get("excess_delay", True) and len(tau):
            first = np.full(n, np.inf)
            np.minimum.at(first, lnk, tau)
            tau = tau - first[lnk]
        fd = self.doppler()
        U, S = G.shape[1:]
        H = np.zeros((len(t), n, U, S, len(f)), np.dtype(p["output"].get("dtype", "complex64")))
        for i, ti in enumerate(t):
            ker = np.exp(2j * np.pi * fd * ti)[:, None] * np.exp(-2j * np.pi * f[None] * (tau - fd * ti / fc)[:, None])
            acc = np.zeros((n, U, S, len(f)), complex)
            np.add.at(acc, lnk, G[..., None] * ker[:, None, None, :])
            H[i] = acc
        out = copy.copy(self)
        out.H = H.reshape(len(t), self.n_tx, self.n_rx, U, S, len(f))
        out.times = t
        return out

    # ---------------------------------------------------------------- stats / plots
    def stats(self) -> dict:
        """Summary statistics of the dataset."""
        best = np.max(self.gain_db, axis=0)
        fin = np.isfinite(best)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ds = np.nanmin(np.where(np.isfinite(self.gain_db), self.delay_spread, np.nan), axis=0) \
                if self.n_tx else np.zeros(0)
        from ..raytrace import KIND_NAMES
        kinds = self.paths["kind"]
        return dict(n_tx=self.n_tx, n_rx=self.n_rx, carrier_ghz=self.fc / 1e9,
                    active_share=float(fin.mean()) if self.n_rx else 0.0,
                    los_share=float(self.los.any(0).mean()) if self.n_rx else 0.0,
                    paths_per_link=float(self.n_paths.mean()) if self.n_rx else 0.0,
                    path_gain_db=dict(median=float(np.median(best[fin])) if fin.any() else None,
                                      p10=float(np.percentile(best[fin], 10)) if fin.any() else None,
                                      p90=float(np.percentile(best[fin], 90)) if fin.any() else None),
                    delay_spread_ns=dict(median=float(np.nanmedian(ds) * 1e9) if np.isfinite(ds).any() else None),
                    paths_by_kind={KIND_NAMES.get(int(k), str(k)): int(np.sum(kinds == k)) for k in np.unique(kinds)},
                    channel_shape=None if self.H is None else list(self.H.shape))

    def gain_map(self, tx: int | None = None):
        """``(ny, nx)`` map of path gain (dB) of transmitter ``tx`` or of the best
        one, NaN where there is no receiver (grid receivers only)."""
        rc = self.grid_rc()
        if rc is None:
            raise ValueError("these receivers are not on a grid")
        g = np.max(self.gain_db, axis=0) if tx is None else self.gain_db[tx]
        m = np.full(self.grid["shape"], np.nan)
        m[rc[0], rc[1]] = np.where(np.isfinite(g), g, np.nan)
        return m

    def plot_coverage(self, tx: int | None = None, ax=None, **kw):
        """Path-gain map (matplotlib)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        try:
            m = self.gain_map(tx)
            x, y = self.grid["x"], self.grid["y"]
            im = ax.imshow(m, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), **kw)
        except ValueError:
            g = np.max(self.gain_db, 0) if tx is None else self.gain_db[tx]
            im = ax.scatter(self.rx_positions[:, 0], self.rx_positions[:, 1], c=g, s=4, **kw)
        ax.plot(*self.tx_positions[:, :2].T, "r^")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        plt.colorbar(im, ax=ax, label="path gain (dB)")
        return ax

    def plot_rays(self, rx: int, tx: int = 0, ax=None):
        """Top view of the paths of one link (matplotlib)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        rows, _ = self._link_rows([tx], [rx])
        for r in rows:
            pts = self.paths["points"][r]
            pts = pts[~np.isnan(pts[:, 0])]
            line = np.r_[self.tx_positions[tx][None], pts, self.rx_positions[rx][None]]
            ax.plot(line[:, 0], line[:, 1], lw=0.8)
        ax.plot(*self.tx_positions[tx, :2], "r^")
        ax.plot(*self.rx_positions[rx, :2], "ko")
        ax.set_aspect("equal")
        return ax

    def plot_pdp(self, rx: int, tx: int = 0, ax=None):
        """Power-delay profile of one link (matplotlib)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        rows, _ = self._link_rows([tx], [rx])
        g = 0.5 * np.sum(np.abs(self.paths["a"][rows]) ** 2, axis=(1, 2))
        ax.stem(self.paths["delay"][rows] * 1e9, 10 * np.log10(g), bottom=-200)
        ax.set_xlabel("delay (ns)")
        ax.set_ylabel("path gain (dB)")
        return ax

    # ---------------------------------------------------------------- io
    def _arrays(self) -> dict:
        a = dict(tx_index=self.tx_index, rx_index=self.rx_index, tx_positions=self.tx_positions,
                 rx_positions=self.rx_positions, tx_orientations=self.tx_orientations,
                 rx_orientations=self.rx_orientations, tx_velocities=self.tx_velocities,
                 rx_velocities=self.rx_velocities)
        for k in _PER_LINK:
            a[k] = getattr(self, k)
        if self.H is not None:
            a["H"] = self.H
        if self.freqs is not None:
            a["freqs"] = self.freqs
        if self.times is not None:
            a["times"] = self.times
        if self.grid is not None:
            a["grid_cell"] = self.grid["cell"]
        for k, v in self.paths.items():
            a["paths_" + k] = v
        return a

    def save(self, path) -> str:
        """Write a compressed ``.npz`` (arrays) with the parameters as JSON."""
        meta = dict(scenario=self.scenario, scenario_sha256=self.scenario_sha256, tx_set=self.tx_set,
                    rx_set=self.rx_set, fc=self.fc, params=self.params,
                    grid=None if self.grid is None else {k: v for k, v in self.grid.items() if k != "cell"})
        np.savez_compressed(path, _meta=np.frombuffer(json.dumps(meta, default=_jd).encode(), np.uint8),
                            **self._arrays())
        return str(path) if str(path).endswith(".npz") else str(path) + ".npz"

    def to_torch(self, device=None):
        """``H`` as a torch tensor (complex64)."""
        import torch
        return torch.as_tensor(self.H, device=device)


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    raise TypeError(type(o).__name__)


def load_dataset(path) -> Dataset:
    """Read a dataset written by :meth:`Dataset.save`."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["_meta"]).decode())
    ds = Dataset()
    ds.scenario, ds.scenario_sha256 = meta["scenario"], meta.get("scenario_sha256")
    ds.tx_set, ds.rx_set, ds.fc, ds.params = meta["tx_set"], meta["rx_set"], float(meta["fc"]), meta["params"]
    for k in ("tx_index", "rx_index", "tx_positions", "rx_positions", "tx_orientations", "rx_orientations",
              "tx_velocities", "rx_velocities") + _PER_LINK:
        setattr(ds, k, z[k])
    ds.H = z["H"] if "H" in z.files else None
    ds.freqs = z["freqs"] if "freqs" in z.files else None
    ds.times = z["times"] if "times" in z.files else None
    ds.grid = None
    if meta.get("grid") is not None:
        ds.grid = dict(meta["grid"], cell=z["grid_cell"])
    ds.paths = {k[6:]: z[k] for k in z.files if k.startswith("paths_")}
    return ds


def merge(*datasets) -> Dataset:
    """Join datasets along the receivers: same scenario link (transmitters,
    carrier, parameters) with different receivers, e.g. two parts of a grid
    or two receiver sets."""
    if len(datasets) == 1 and isinstance(datasets[0], (list, tuple)):
        datasets = datasets[0]
    a = datasets[0]
    for d in datasets[1:]:
        if d.fc != a.fc or not np.array_equal(d.tx_index, a.tx_index) or d.tx_set != a.tx_set:
            raise ValueError("merge needs the same transmitters and carrier")
        if (a.H is None) != (d.H is None) or (a.H is not None and a.H.shape[-3:] != d.H.shape[-3:]):
            raise ValueError("merge needs the same channel shape (arrays and subcarriers)")
        if (a.times is None) != (d.times is None) or (a.times is not None and not np.array_equal(a.times, d.times)):
            raise ValueError("merge needs the same instants")
    out = copy.copy(a)
    out.rx_index = np.concatenate([d.rx_index for d in datasets])
    for k in ("rx_positions", "rx_orientations", "rx_velocities", "_traced_rx_velocities"):
        if all(hasattr(d, k) for d in datasets):
            setattr(out, k, np.concatenate([getattr(d, k) for d in datasets]))
    for k in _PER_LINK:
        setattr(out, k, np.concatenate([getattr(d, k) for d in datasets], axis=1))
    if a.H is not None:
        out.H = np.concatenate([d.H for d in datasets], axis=-4)
    out.rx_set = "+".join(dict.fromkeys(d.rx_set for d in datasets))
    out.grid = None if any(d.grid is None for d in datasets) or len({d.rx_set for d in datasets}) > 1 else \
        dict(a.grid, cell=np.concatenate([d.grid["cell"] for d in datasets]))
    # paths: rebuild tx-major order over the joined receivers
    from .format import merge_flat
    parts = []
    for t in range(a.n_tx):
        for d in datasets:
            rows, off = d._link_rows([t], np.arange(d.n_rx))
            parts.append({**{k: v[rows] for k, v in d.paths.items() if k != "offsets"}, "offsets": off})
    out.paths = merge_flat(parts)
    return out
