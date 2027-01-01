"""Link-level channel generation: from layout to channel coefficients.

The pipeline follows TR 38.901 Sec. 7.5 / 7.6 and adds QuaDRiGa-style
*drifting*: every ray is anchored to a last-bounce scatterer (LBS) placed in
the 3-D scene, so delays, arrival angles, phases and Doppler shifts evolve
continuously and geometrically while the terminal moves along its track.
"""
from __future__ import annotations

import math
import copy
import warnings
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import backend as _backend

from .absorption import STANDARD_ATMOSPHERE, specific_attenuation
from .antenna import AntennaArray
from .clusters import ClusterSet, generate_clusters
from .geometry import SPEED_OF_LIGHT, angles_of, rotation_matrix, unit_vector, wavelength
from .layout import Receiver, Transmitter
from .random_fields import FieldBank, key_text
import dataclasses

from .scenarios.tr38901 import LSP_NAMES, LinkParams, Scenario, car_loss, get_scenario, o2i_loss

# TR 38.901 Table 7.6-13-1: k1 and Beta(alpha, beta) for s_TRP
NEAR_FIELD_TABLE = {"UMa": (2, 1.93, 1.33), "UMi": (2, 1.53, 1.42),
                    "InH": (4, 1.25, 1.27), "InF": (4, 1.38, 1.26)}


# position of (SF, K, DS, ASD, ASA, ZSD, ZSA) in the order of params.LSPS
_XPR_ORDER = [2, 1, 0, 3, 4, 5, 6]


def _nf_key(name):
    for k in NEAR_FIELD_TABLE:
        if name.startswith(k):
            return k
    raise ValueError(f"TR 38.901 Table 7.6-13-1 has no near-field parameters for {name}")


class ExtrapolationWarning(UserWarning):
    """A model is used outside the frequency range it was specified for."""


_erf = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    return 0.5 * (1.0 + np.asarray(_erf(np.asarray(x, dtype=float) / math.sqrt(2.0)), dtype=float))


def psd_sqrt(c: np.ndarray) -> np.ndarray:
    """Matrix square root of a correlation matrix, repairing it if not PSD."""
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-6, None)
    c2 = (v * w) @ v.T
    d = np.sqrt(np.diag(c2))
    c2 = c2 / np.outer(d, d)
    return np.linalg.cholesky(c2 + 1e-12 * np.eye(len(c2)))


# --------------------------------------------------------------------------- #
@dataclass
class Channel:
    """Channel of one TX-RX link over a track.

    Attributes
    ----------
    coeff : complex array ``(T, n_rx, n_tx, P)`` - path coefficients including
        path loss, shadowing, antenna patterns and polarisation.
    delays : float array ``(T, P)`` - absolute path delays in seconds.
    """

    coeff: np.ndarray
    delays: np.ndarray
    fc: float
    times: np.ndarray
    rx_positions: np.ndarray
    tx_position: np.ndarray
    state: str
    los: bool
    loss_db: np.ndarray
    lsp: dict
    path_info: dict = field(default_factory=dict)
    clusters: ClusterSet | None = None
    segments: list = field(default_factory=list)
    version: str = ""
    name: str = ""
    element_delays: np.ndarray | None = None    # (T, n_rx, n_tx, P) or None

    def __post_init__(self):
        if not self.version:
            from . import __version__
            self.version = __version__

    @property
    def n_snapshots(self):
        return self.coeff.shape[0]

    @property
    def n_paths(self):
        return self.coeff.shape[-1]

    @property
    def shape(self):
        return self.coeff.shape

    def frequency_response(self, bandwidth: float, n_subcarriers: int = 0, snapshots=None,
                           excess_delay: bool = True, as_numpy: bool = True, carriers=None):
        """Frequency response ``(T, F, n_rx, n_tx)`` over ``n_subcarriers`` across ``bandwidth``.

        ``carriers`` (optional) gives arbitrary carrier positions instead, as
        fractions of ``bandwidth`` relative to the centre frequency (e.g.
        ``[-0.5, 0, 0.25]``). With ``excess_delay`` the propagation delay of the
        first path is removed (sets the timing reference to the earliest
        arrival). Runs on the active compute backend (see
        :func:`propagon.set_backend`); with ``as_numpy=False`` the backend array
        is returned and stays on the device.
        """
        sel = slice(None) if snapshots is None else snapshots
        c = self.coeff[sel]
        if carriers is not None:
            f = np.asarray(carriers, float) * bandwidth
        else:
            f = _backend.subcarrier_frequencies(bandwidth, n_subcarriers)
        if self.element_delays is not None:    # every antenna pair has its own delays
            tau = self.element_delays[sel]
            if excess_delay:
                tau = tau - tau.min(axis=(1, 2, 3), keepdims=True)
            T, U, S, Np = c.shape
            h = _backend.frequency_response(c.reshape(-1, 1, 1, Np), tau.reshape(-1, Np), f,
                                            as_numpy=as_numpy).reshape(T, U, S, len(f))
            return h.permute(0, 3, 1, 2) if hasattr(h, "permute") else h.transpose(0, 3, 1, 2)
        tau = self.delays[sel]
        if excess_delay:
            tau = tau - tau.min(axis=-1, keepdims=True)
        return _backend.frequency_response(c, tau, f, as_numpy=as_numpy)

    def path_powers(self, snapshot: int = 0):
        """Power per path summed over all antenna pairs, linear."""
        return np.sum(np.abs(self.coeff[snapshot]) ** 2, axis=(0, 1))

    def received_power_db(self):
        """Mean received power per snapshot (average over antenna pairs) in dB."""
        p = np.mean(np.sum(np.abs(self.coeff) ** 2, axis=-1), axis=(1, 2))
        return 10 * np.log10(p + 1e-300)

    def rms_delay_spread(self, snapshot: int = 0):
        p = self.path_powers(snapshot)
        t = self.delays[snapshot]
        p = p / p.sum()
        m = np.sum(p * t)
        return float(np.sqrt(np.sum(p * (t - m) ** 2)))

    def impulse_response(self, sample_rate: float, n_taps: int, snapshot: int = 0,
                         as_numpy: bool = True):
        """Band-limited (sinc) tapped delay line ``(n_rx, n_tx, n_taps)``."""
        if self.element_delays is not None:
            c, tau = self.coeff[snapshot], self.element_delays[snapshot]
            U, S, Np = c.shape
            # an extra zero-power path at the common first arrival keeps one time reference
            t = np.concatenate([tau.reshape(-1, Np), np.full((U * S, 1), tau.min())], axis=1)
            c = np.concatenate([c.reshape(-1, Np), np.zeros((U * S, 1))], axis=1)
            return _backend.impulse_response(c[:, None, None], t, sample_rate, n_taps,
                                             as_numpy=as_numpy).reshape(U, S, n_taps)
        h = _backend.impulse_response(self.coeff[snapshot:snapshot + 1],
                                      self.delays[snapshot:snapshot + 1], sample_rate, n_taps,
                                      as_numpy=as_numpy)
        return h[0]

    def save(self, path: str):
        """Save to a compressed ``.npz`` file (read back with :meth:`load`)."""
        extra = {} if self.element_delays is None else {"element_delays": self.element_delays}
        for k, v in self.path_info.items():
            if isinstance(v, np.ndarray) and v.dtype != object:
                extra["pi_" + k] = v
        np.savez_compressed(path, coeff=self.coeff, delays=self.delays, fc=self.fc,
                            times=self.times, rx_positions=self.rx_positions,
                            tx_position=self.tx_position, loss_db=self.loss_db,
                            state=self.state, los=self.los, version=self.version,
                            name=self.name, **extra)

    @classmethod
    def load(cls, path, snapshots=None) -> "Channel":
        """Read a channel saved with :meth:`save`; ``snapshots`` (index or slice)
        loads part of it."""
        z = np.load(path, allow_pickle=False)
        sel = slice(None) if snapshots is None else snapshots
        tx = z["tx_position"]
        info = {k[3:]: z[k] for k in z.files if k.startswith("pi_")}
        return cls(coeff=z["coeff"][sel], delays=z["delays"][sel], fc=float(z["fc"]),
                   times=z["times"][sel], rx_positions=z["rx_positions"][sel],
                   tx_position=tx[sel] if tx.ndim == 2 else tx,
                   state=str(z["state"]) if "state" in z.files else "",
                   los=bool(z["los"]) if "los" in z.files else False,
                   loss_db=np.atleast_1d(z["loss_db"])[sel] if np.ndim(z["loss_db"]) else z["loss_db"],
                   lsp={}, path_info=info,
                   version=str(z["version"]) if "version" in z.files else "",
                   name=str(z["name"]) if "name" in z.files else "",
                   element_delays=z["element_delays"][sel] if "element_delays" in z.files else None)

    def copy(self) -> "Channel":
        import copy as _c
        return _c.deepcopy(self)

    def _subset(self, rx=None, tx=None, snap=None) -> "Channel":
        new = self.copy()
        t = slice(None) if snap is None else snap
        new.coeff = self.coeff[t]
        if rx is not None:
            new.coeff = new.coeff[:, rx]
        if tx is not None:
            new.coeff = new.coeff[:, :, tx]
        if self.element_delays is not None:
            e = self.element_delays[t]
            e = e if rx is None else e[:, rx]
            new.element_delays = e if tx is None else e[:, :, tx]
        if snap is not None:
            new.delays = self.delays[t]
            new.times = self.times[t]
            new.rx_positions = self.rx_positions[t]
            if np.ndim(self.loss_db):
                new.loss_db = np.asarray(self.loss_db)[t]
            if np.ndim(self.tx_position) == 2:
                new.tx_position = self.tx_position[t]
        return new

    def split_rx(self, groups) -> list:
        """One channel per group of receive antennas (lists of indices)."""
        return [self._subset(rx=np.asarray(g, int)) for g in groups]

    def split_tx(self, groups) -> list:
        """One channel per group of transmit antennas (lists of indices)."""
        return [self._subset(tx=np.asarray(g, int)) for g in groups]

    def split_snapshots(self, groups) -> list:
        """One channel per group of snapshots (lists of indices or slices)."""
        return [self._subset(snap=g if isinstance(g, slice) else np.asarray(g, int)) for g in groups]

    def swap_tx_rx(self) -> "Channel":
        """Reverse link (uplink <-> downlink): antennas, positions and angles
        swapped (valid for a static transmitter)."""
        new = self.copy()
        new.coeff = np.swapaxes(self.coeff, 1, 2)
        if self.element_delays is not None:
            new.element_delays = np.swapaxes(self.element_delays, 1, 2)
        tx = np.asarray(self.tx_position, float)
        new.tx_position = self.rx_positions[0].copy() if tx.ndim == 1 else self.rx_positions.copy()
        new.rx_positions = np.broadcast_to(tx, self.rx_positions.shape).copy()
        info = dict(self.path_info)
        for a, b in (("aoa", "aod"), ("zoa", "zod"), ("scatterers", "first_bounce")):
            if a in info or b in info:
                info[a], info[b] = self.path_info.get(b), self.path_info.get(a)
        new.path_info = info
        return new

    def interpolate(self, positions=None, times=None, method: str = "linear") -> "Channel":
        """Channel at other points along the track: ``positions`` are distances
        [m] from the track start, or ``times`` [s]. Delays and path amplitudes
        are interpolated linearly, phases along their unwrapped trajectory
        (``method="linear"``) or with a cubic spline of the unwrapped phase
        (``"cubic"``). Times are first mapped to distances along the track, so
        stops hold the channel. The input needs at least about four samples per
        wavelength. Used for variable speed and sample-rate changes."""
        if (positions is None) == (times is None):
            raise ValueError("give positions (distances) or times")
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.rx_positions, axis=0), axis=1))])
        if times is not None:   # map times to distances, then interpolate along the track
            t_out = np.asarray(times, float)
            kt = np.concatenate([[True], np.diff(self.times) > 0])
            dst = np.interp(t_out, self.times[kt], dist[kt])
        else:
            t_out = None
            dst = np.asarray(positions, float)
        src = dist
        keep = np.concatenate([[True], np.diff(src) > 0])
        src = src[keep]
        c = self.coeff[keep]
        T, U, S, P = c.shape

        def lin(y):   # interpolate along axis 0
            y2 = y.reshape(y.shape[0], -1)
            return np.stack([np.interp(dst, src, y2[:, i]) for i in range(y2.shape[1])], 1) \
                .reshape((dst.size,) + y.shape[1:])
        amp = np.abs(c)
        ph = np.unwrap(np.angle(c), axis=0)
        if method == "cubic" and src.size >= 4:
            ph_i = _cubic(src, ph.reshape(ph.shape[0], -1), dst).reshape((dst.size,) + ph.shape[1:])
        elif method in ("linear", "cubic"):
            ph_i = lin(ph)
        else:
            raise ValueError("method must be 'linear' or 'cubic'")
        new = self.copy()
        new.coeff = lin(amp) * np.exp(1j * ph_i)
        new.delays = lin(self.delays[keep])
        if self.element_delays is not None:
            new.element_delays = lin(self.element_delays[keep])
        new.rx_positions = lin(self.rx_positions[keep])
        new.times = np.interp(dst, src, self.times[keep]) if t_out is None else t_out
        if np.ndim(self.loss_db):
            new.loss_db = np.interp(dst, src, np.asarray(self.loss_db)[keep])
        if np.ndim(self.tx_position) == 2:
            new.tx_position = lin(self.tx_position[keep])
        return new

    def quantize_delays(self, sample_rate: float, max_taps: int | None = None,
                        merge: bool = True) -> "Channel":
        """Put the paths on the sampling grid of ``sample_rate``: each path is
        split over the two neighbouring taps with amplitude weights (1 - f)
        and f, f its fractional delay. ``merge`` adds paths that land on the
        same tap; ``max_taps`` keeps the strongest taps. Delays become shared
        by all snapshots (the union of the taps used). Delays per antenna pair
        (``element_delays``) are replaced by the path delays."""
        dt = 1.0 / sample_rate
        k = np.floor(self.delays / dt + 1e-9).astype(int)          # (T, P)
        f = self.delays / dt - k
        taps = np.unique(np.concatenate([k.ravel(), (k + 1).ravel()]))
        if not merge:
            new = self.copy()
            new.element_delays = None
            new.coeff = np.concatenate([self.coeff * (1 - f)[:, None, None, :],
                                        self.coeff * f[:, None, None, :]], -1)
            new.delays = np.concatenate([k, k + 1], -1) * dt
            return new
        T, U, S, P = self.coeff.shape
        pos = {t: i for i, t in enumerate(taps)}
        out = np.zeros((T, U, S, taps.size), complex)
        for p in range(P):
            i0 = np.vectorize(pos.get)(k[:, p])
            i1 = np.vectorize(pos.get)(k[:, p] + 1)
            for t in range(T):
                out[t, :, :, i0[t]] += self.coeff[t, :, :, p] * (1 - f[t, p])
                out[t, :, :, i1[t]] += self.coeff[t, :, :, p] * f[t, p]
        used = np.abs(out).sum((0, 1, 2)) > 0
        out, taps = out[..., used], taps[used]
        if max_taps is not None and taps.size > max_taps:
            strongest = np.sort(np.argsort((np.abs(out) ** 2).sum((0, 1, 2)))[::-1][:max_taps])
            out, taps = out[..., strongest], taps[strongest]
        new = self.copy()
        new.element_delays = None
        new.coeff = out
        new.delays = np.broadcast_to(taps * dt, (T, taps.size)).copy()
        new.path_info = {}
        return new


def combine_channels(channels, axis: str = "tx") -> Channel:
    """Join channels of one receiver from several transmitters (``axis="tx"``)
    or of several receivers on one track from one transmitter (``"rx"``) into
    one channel: antennas are stacked and the paths of each input occupy
    their own columns (zeros elsewhere). Snapshots must match."""
    chs = list(channels)
    T = chs[0].n_snapshots
    if any(c.n_snapshots != T for c in chs):
        raise ValueError("channels need the same number of snapshots")
    ax = 2 if axis == "tx" else 1
    sizes = [c.coeff.shape[ax] for c in chs]
    P = sum(c.n_paths for c in chs)
    other = chs[0].coeff.shape[1 if ax == 2 else 2]
    if any(c.coeff.shape[1 if ax == 2 else 2] != other for c in chs):
        raise ValueError("the other antenna dimension must match")
    shape = (T, sum(sizes), other, P) if ax == 1 else (T, other, sum(sizes), P)
    coeff = np.zeros(shape, complex)
    delays = np.zeros((T, P))
    elem = None
    if any(c.element_delays is not None for c in chs):
        elem = np.broadcast_to(np.concatenate([c.delays for c in chs], -1)[:, None, None],
                               shape).copy()
    a0, p0 = 0, 0
    for c, n in zip(chs, sizes):
        sl = slice(p0, p0 + c.n_paths)
        if ax == 1:
            coeff[:, a0:a0 + n, :, sl] = c.coeff
        else:
            coeff[:, :, a0:a0 + n, sl] = c.coeff
        delays[:, sl] = c.delays
        if c.element_delays is not None:
            block = (slice(None), slice(a0, a0 + n)) if ax == 1 else \
                (slice(None), slice(None), slice(a0, a0 + n))
            elem[(*block, slice(None), sl) if ax == 1 else (*block, sl)] = c.element_delays
        a0, p0 = a0 + n, p0 + c.n_paths
    new = chs[0].copy()
    new.coeff, new.delays, new.path_info, new.clusters = coeff, delays, {}, None
    new.element_delays = elem
    return new


def _cubic(x, y, xi):
    """Natural cubic spline through (x, y[:, m]) evaluated at xi (Thomas
    algorithm, vectorised over the columns of y; numpy only)."""
    y = np.asarray(y, float)
    one = y.ndim == 1
    y = y.reshape(y.shape[0], -1)
    n = x.size
    h = np.diff(x)
    lo = np.zeros(n)
    di = np.ones(n)
    up = np.zeros(n)
    r = np.zeros_like(y)
    lo[1:-1], di[1:-1], up[1:-1] = h[:-1], 2 * (h[:-1] + h[1:]), h[1:]
    r[1:-1] = 3 * ((y[2:] - y[1:-1]) / h[1:, None] - (y[1:-1] - y[:-2]) / h[:-1, None])
    cp = np.zeros(n)
    dp = np.zeros_like(y)
    cp[0], dp[0] = up[0] / di[0], r[0] / di[0]
    for i in range(1, n):
        m = di[i] - lo[i] * cp[i - 1]
        cp[i] = up[i] / m
        dp[i] = (r[i] - lo[i] * dp[i - 1]) / m
    c = np.zeros_like(y)
    c[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        c[i] = dp[i] - cp[i] * c[i + 1]
    b = (y[1:] - y[:-1]) / h[:, None] - h[:, None] * (2 * c[:-1] + c[1:]) / 3
    d = (c[1:] - c[:-1]) / (3 * h[:, None])
    j = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, n - 2)
    t = (xi - x[j])[:, None]
    out = y[j] + b[j] * t + c[j] * t ** 2 + d[j] * t ** 3
    return out[:, 0] if one else out


@dataclass
class Scatterers:
    """Scatterer positions of the rays of one link at its reference position.

    ``last_bounce`` and ``first_bounce`` are ``(R, 3)`` positions (receiver and
    transmitter side; rays of cluster ``n`` are the rows ``n M`` to ``(n + 1) M``),
    ``length`` the ``(R,)`` total path lengths [m]. ``length=None`` takes the length
    of the polyline transmitter - first bounce - last bounce - receiver, as needed after the
    scatterers were moved."""

    last_bounce: np.ndarray
    first_bounce: np.ndarray
    length: np.ndarray | None = None

    def path_length(self, p_rx, p_tx) -> np.ndarray:
        if self.length is not None:
            return self.length
        return (np.linalg.norm(self.last_bounce - p_rx, axis=1)
                + np.linalg.norm(self.last_bounce - self.first_bounce, axis=1)
                + np.linalg.norm(self.first_bounce - p_tx, axis=1))


# --------------------------------------------------------------------------- #
class Simulation:
    """Generate channels for a scenario.

    Parameters
    ----------
    scenario: scenario name (``"UMa"``, ``"UMi"``, ``"RMa"``, ``"InH"``) or object.
    fc: carrier frequency in Hz, or a list of frequencies: :meth:`run` then returns
        one channel per carrier with shared randomness (:meth:`run_multifrequency`).
    seed: master seed; the same seed and layout reproduce the same channels.
        ``None`` (default) is the same as 0, so repeated runs give the same channels:
        for independent draws give every run its own seed.
    spherical_waves: use exact element-wise path lengths at both ends (to
        the first- and last-bounce scatterers, and for the LOS path) instead
        of the plane-wave approximation. Needed for near-field / extremely
        large arrays.
    atmosphere: gaseous absorption (ITU-R P.676) applied to every path over
        its own length. ``"standard"`` (default) is sea level, 15 deg C and
        7.5 g/m^3 water vapour; pass a dict with ``pressure_hpa``,
        ``temperature_k`` and ``humidity_gm3`` for other weather, or
        ``None`` to switch absorption off (as in the 38.901 calibration).
    visibility: a :class:`~propagon.xlmimo.Visibility` for spatial
        non-stationarity across a large TX array (each cluster is seen by
        only part of the array). ``None`` (default): every element sees
        every cluster.
    release: 3GPP table release (19 default, or 18) for the TR 38.901
        scenarios given by name, here or on a track; ignored for a scenario
        object and for the scenarios of other reports.
    n_clusters: number-of-clusters variability (TR 38.901 Sec. 7.6.15).
        ``None`` uses Table 7.5-6; ``"random"`` draws N per link uniformly
        from the scenario's [D1, D2] range in Table 7.6.15-1; an int fixes N;
        a callable ``f(state, (D1, D2), rng) -> int`` lets you choose.
    near_field: how far the first- and last-bounce scatterers are, which sets
        the wavefront curvature when ``spherical_waves=True``. ``"geometric"``
        (default) places them on the single-bounce ellipse of each ray's path
        length; ``"3gpp"`` uses TR 38.901 Rel-19 Sec. 7.6.13: d1 = s_TRP L,
        d2 = s_UE L with s from Table 7.6-13-1 (UMa, UMi, InH, InF).
    polarization_variability: apply the per-ray polarization power
        variability of TR 38.901 Sec. 7.6.16 (N(0, 3^2) dB per component).
    faraday_rotation: rotate the polarization of every path by the Faraday
        angle psi = 108 / f^2 deg (TR 38.811 Sec. 6.8.2). ``None`` (default)
        turns it on for satellite (NTN) scenarios only.
    scene: a :class:`propagon.scene.Scene` (map of the site). Outdoor links
        then take their LOS state from the map geometry (straight path
        blocked or not) instead of the LOS probability, and a receiver
        standing inside a mapped building becomes an O2I user whose indoor
        distance is its distance to the nearest wall. Path loss, spreads and
        clusters still follow the scenario's statistics; ray-traced paths
        come with the 2.0 ray tracer.
    use_3gpp_baseline: strict TR 38.901 baseline mode. Path angles, delays,
        path loss and shadowing stay at their values at the start of each
        segment; only the phases rotate with the Doppler shift of each ray
        (Sec. 7.5 step 11), and array phases use plane waves. Meant for short
        tracks (a warning is raised beyond 10 m). Default ``False`` uses
        Propagon's geometric drifting.
    absolute_delays: ``True`` (default) returns absolute path delays; ``False``
        removes the LOS delay so the direct path arrives at 0 s.
    random_initial_phase: ``False`` starts every ray with zero phase
        (deterministic tests); default ``True`` draws them uniformly.
    sample_density: samples per half wavelength used by
        :attr:`samples_per_meter` / :meth:`set_speed` to size tracks
        (1 is the spatial sampling limit; 2 or more allows interpolation).
    link_consistency: which positions the random fields depend on. ``"rx"``:
        each transmitter has its own fields over the receiver position, so links to
        different transmitters are independent. ``"both"``: the LOS state, the
        large-scale parameters (and with ``ssf_consistency`` the clusters) are reciprocal
        functions of both positions, so nearby transmitters see similar values and
        the values stay consistent when either end moves. Default: ``"both"`` for
        a moving transmitter, ``"rx"`` otherwise (always ``"rx"`` for satellites).
    k_profile: ``True`` lets the Ricean K-factor of a link with a direct path
        follow its random field along the track instead of keeping its value
        at the start of the segment.
    element_delays: ``True`` also stores a delay for every antenna pair
        (:attr:`Channel.element_delays`), for arrays that are large compared with
        the bandwidth's distance resolution (beam squint).
    spread_matching: ``True`` scales the path delays and angles of every link so
        that its delay and angular spreads equal the drawn large-scale values (the
        method of mmMAGIC D2.2 Secs. 4.5.1-4.5.2) instead of the statistical scaling of
        TR 38.901. ``None`` (default) leaves it to the scenario.
    o2i_low_loss: share of low-loss buildings (0 to 1) for indoor users without an
        ``o2i_model``. The choice is spatially consistent over ``o2i_corr_dist`` metres, so
        neighbours are in the same kind of building. ``None`` (default) uses ``Receiver.high_loss``.
    o2i_shared: ``True`` gives an indoor user the same building loss and indoor distance
        towards every transmitter, instead of a new draw for each one.
    o2i_max_depth: largest indoor distance in metres (default: the scenario's).

    NTN scenarios (TR 38.811, e.g. ``"NTN-Urban"``) take their gaseous
    absorption on the slant path from the scenario (eq. 6.6-8) instead of
    per metre of path, and their indoor users get the building entry loss.

    TR 38.901 covers 0.5-100 GHz. Above 100 GHz (a warning says so) the
    delay/angle-spread tables are held at their 100 GHz values, the path-loss
    formulas keep their frequency term, and molecular absorption is
    modelled line by line.
    """

    def __init__(self, scenario="UMa", fc: float | list = 3.5e9, seed: int | None = None,
                 spherical_waves: bool = False, atmosphere="standard", visibility=None,
                 release: int | None = None, n_clusters=None,
                 polarization_variability: bool = False, near_field: str = "geometric",
                 faraday_rotation=None, scene=None, use_3gpp_baseline: bool = False,
                 absolute_delays: bool = True, random_initial_phase: bool = True,
                 sample_density: float = 2.5, autocorrelation: str = "exp",
                 n_sinusoids: int = 512, sos_dims: int = 2, ssf_consistency: bool = False,
                 absolute_toa: bool = False, subpath_method: str | None = None,
                 bandwidth: float | None = None, drifting: str = "single",
                 scatterer_min_distance: float | None = None, ground_reflection=None,
                 polarization: str = "3gpp", anchor_fc: float | None = None,
                 link_consistency: str | None = None, k_profile: bool = False,
                 element_delays: bool = False, spread_matching: bool | None = None,
                 o2i_low_loss: float | None = None, o2i_corr_dist: float = 50.0,
                 o2i_shared: bool = False, o2i_max_depth: float | None = None):
        # several carriers: run() returns one channel per carrier (see run_multifrequency)
        self.frequencies = None
        if np.ndim(fc):
            self.frequencies = [float(f) for f in np.ravel(fc)]
            if not self.frequencies:
                raise ValueError("fc must hold at least one frequency")
            fc = self.frequencies[0]
        if o2i_low_loss is not None and not 0 <= o2i_low_loss <= 1:
            raise ValueError("o2i_low_loss is a fraction between 0 and 1")
        self.o2i_low_loss = o2i_low_loss
        self.o2i_corr_dist = float(o2i_corr_dist)
        self.o2i_shared = bool(o2i_shared)
        self.o2i_max_depth = o2i_max_depth
        self.scenario: Scenario = get_scenario(scenario, release)
        self.release = release
        if autocorrelation not in ("exp", "gauss", "comb") and not callable(autocorrelation):
            raise ValueError("autocorrelation must be 'exp', 'gauss', 'comb' or a callable")
        if sos_dims not in (2, 3):
            raise ValueError("sos_dims must be 2 (horizontal plane) or 3")
        if drifting not in ("single", "multi"):
            raise ValueError("drifting must be 'single' or 'multi'")
        self.autocorrelation = autocorrelation
        self.n_sinusoids = int(n_sinusoids)
        self.sos_dims = int(sos_dims)
        self.ssf_consistency = bool(ssf_consistency)
        self.absolute_toa = bool(absolute_toa)
        if self.absolute_toa:
            from .consistency import atoa_params
            if atoa_params(self.scenario) is None:
                raise ValueError(f"{self.scenario.name} has no absolute-time-of-arrival parameters")
        self.subpath_method = subpath_method
        self.bandwidth = bandwidth
        self.drifting = drifting
        self.scatterer_min_distance = scatterer_min_distance
        self.ground_reflection = ground_reflection
        if polarization not in ("3gpp", "geometric"):
            raise ValueError("polarization must be '3gpp' or 'geometric'")
        self.polarization = polarization
        if link_consistency not in (None, "rx", "both"):
            raise ValueError("link_consistency must be None, 'rx' or 'both'")
        if link_consistency == "both" and getattr(self.scenario, "slant_path", False):
            raise ValueError("link_consistency='both' does not apply to satellite scenarios")
        self.link_consistency = link_consistency
        self.k_profile = bool(k_profile)
        self.element_delays = bool(element_delays)
        self.spread_matching = spread_matching
        self.anchor_fc = None if anchor_fc is None else float(anchor_fc)
        self._anchor_sim = None
        self.use_3gpp_baseline = bool(use_3gpp_baseline)
        self.absolute_delays = bool(absolute_delays)
        self.random_initial_phase = bool(random_initial_phase)
        self.sample_density = float(sample_density)
        if self.use_3gpp_baseline and spherical_waves:
            raise ValueError("spherical_waves is not part of the 3GPP baseline model")
        self.scene = scene
        self.fc = float(fc)
        fmin = getattr(self.scenario, "fc_min", 0.5) * 1e9
        if not min(0.5e9, fmin) <= self.fc <= 1e12:
            raise ValueError("fc must be between 0.5 GHz and 1 THz")
        if self.fc > 100e9:
            warnings.warn(f"{self.fc / 1e9:g} GHz is above the 100 GHz range of TR 38.901; "
                          "spreads use the 100 GHz tables, path loss is extrapolated", ExtrapolationWarning,
                          stacklevel=2)
        else:
            sc = self.scenario
            f = self.fc / 1e9
            if f > sc.fc_max_lsp or f > sc.fc_max_pl:
                warnings.warn(f"{sc.name}: TR 38.901 specifies the LSP table up to "
                              f"{sc.fc_max_lsp:g} GHz and the path loss up to {sc.fc_max_pl:g} GHz; "
                              f"{f:g} GHz is extrapolated", ExtrapolationWarning, stacklevel=2)
        if isinstance(n_clusters, str) and n_clusters != "random":
            raise ValueError("n_clusters must be None, 'random', an int or a callable")
        self.n_clusters = n_clusters
        self.polarization_variability = bool(polarization_variability)
        if near_field not in ("geometric", "3gpp"):
            raise ValueError("near_field must be 'geometric' or '3gpp'")
        if near_field == "3gpp":
            _nf_key(self.scenario.table_name or self.scenario.name)
        self.near_field = near_field
        self.seed = seed
        self.spherical_waves = spherical_waves
        self.visibility = visibility
        if isinstance(atmosphere, str):
            if atmosphere != "standard":
                raise ValueError("atmosphere must be 'standard', a dict or None")
            atmosphere = dict(STANDARD_ATMOSPHERE)
        self.atmosphere = atmosphere
        slant = getattr(self.scenario, "slant_path", False)
        self.gamma_db_per_m = (0.0 if atmosphere is None or slant else
                               float(specific_attenuation(self.fc_ghz, **atmosphere)) / 1e3)
        if faraday_rotation is None:
            faraday_rotation = bool(getattr(self.scenario, "faraday", False))
        self.faraday_rotation = bool(faraday_rotation)
        self.fields = FieldBank(seed, autocorrelation, self.n_sinusoids, self.sos_dims)

    @property
    def fc_ghz(self):
        return self.fc / 1e9

    @property
    def samples_per_meter(self) -> float:
        """Track samples per metre for :attr:`sample_density` samples per half wavelength."""
        return 2.0 * self.fc * self.sample_density / SPEED_OF_LIGHT

    def set_speed(self, speed_kmh: float, sampling_rate_s: float) -> float:
        """Choose the sample density so that a terminal at ``speed_kmh`` sampled every
        ``sampling_rate_s`` seconds gets one snapshot per sample; returns it."""
        v = speed_kmh / 3.6
        self.sample_density = SPEED_OF_LIGHT / (2.0 * self.fc * v * sampling_rate_s)
        return self.sample_density

    def checksum(self) -> int:
        """Checksum of the simulation settings (changes when any setting changes)."""
        keys = ("fc", "seed", "spherical_waves", "near_field", "n_clusters",
                "polarization_variability", "faraday_rotation", "use_3gpp_baseline",
                "absolute_delays", "random_initial_phase", "sample_density", "autocorrelation",
                "n_sinusoids", "sos_dims", "ssf_consistency", "absolute_toa", "subpath_method",
                "bandwidth", "drifting", "scatterer_min_distance", "ground_reflection",
                "polarization", "anchor_fc", "link_consistency", "k_profile", "element_delays",
                "spread_matching", "o2i_low_loss", "o2i_corr_dist", "o2i_shared", "o2i_max_depth",
                "frequencies")
        s = key_text([(k, getattr(self, k)) for k in keys] + [repr(self.scenario),
                  getattr(self.scenario, "release", None), repr(self.atmosphere),
                  repr(self.visibility)])
        return zlib.crc32(s.encode())

    # ------------------------------------------------------------------ #
    def _both_ends(self, tx: Transmitter) -> bool:
        """Whether the random fields depend on both positions of a link."""
        if getattr(self.scenario, "slant_path", False):
            return False
        return tx.moving if self.link_consistency is None else self.link_consistency == "both"

    def _draw(self, name: tuple, tx: Transmitter, corr_dist: float, p_rx, p_tx):
        """Spatially correlated standard-normal values at the given positions."""
        if self._both_ends(tx):
            v = self.fields.multi(("link",) + name, corr_dist, 1, dual=True).normal(p_rx, p_tx)
            return np.asarray(v, dtype=float)
        return self.fields.get((name[0], tx.key) + name[1:], corr_dist)(p_rx)

    def _link_rng(self, tx: Transmitter, rx: Receiver) -> np.random.Generator:
        keys = [zlib.crc32(key_text(tx.key).encode()),
                zlib.crc32(key_text(tuple(np.round(rx.track.positions[0], 3))).encode()),
                zlib.crc32(rx.name.encode())]
        return np.random.default_rng(np.random.SeedSequence(
            [0 if self.seed is None else self.seed] + keys))

    def _o2i_rng(self, rx: Receiver, p) -> np.random.Generator:
        """Generator for the building loss of one receiver, the same for every transmitter."""
        keys = [zlib.crc32(b"o2i"), zlib.crc32(key_text(tuple(np.round(p, 3))).encode()),
                zlib.crc32(rx.name.encode())]
        return np.random.default_rng(np.random.SeedSequence([0 if self.seed is None else self.seed] + keys))

    def large_scale(self, tx: Transmitter, rx: Receiver, rng=None, idx=None,
                    force_state: str | None = None) -> dict:
        """LOS state, link parameters, LSPs and total loss along (part of) the track.

        ``idx`` selects snapshots (default: all); the state and the
        parameters are taken at the first selected snapshot. ``force_state``
        (``"LOS"`` or ``"NLOS"``) overrides the drawn LOS state of an outdoor link.
        """
        sc = self.scenario
        rng = rng or self._link_rng(tx, rx)
        T_all = rx.track.n_snapshots
        idx = np.arange(T_all) if idx is None else np.asarray(idx)
        P = rx.track.positions[idx]
        Ptx = tx.positions(T_all)[idx]
        d = Ptx - P
        d2d = np.hypot(d[:, 0], d[:, 1])
        d3d = np.linalg.norm(d, axis=1)
        h_bs = Ptx[:, 2]
        h_ut = P[:, 2]

        indoor = (bool(rx.indoor) or getattr(sc, "always_o2i", False)) and not sc.indoor
        in_scene = (self.scene is not None and not sc.indoor
                    and int(self.scene.inside(P[0])[0]) >= 0)
        if in_scene:  # the receiver stands inside a building of the map
            indoor = True
        bel = indoor and getattr(sc, "o2i_mode", None) == "bel"
        if bel:  # NTN: outdoor LOS/NLOS state plus building entry loss
            indoor = False
        o2i_rng = self._o2i_rng(rx, P[0]) if indoor and self.o2i_shared else rng
        if indoor:
            d_in = rx.d2d_in
            if d_in is None and in_scene:
                d_in = self.scene.depth_inside(P[0])
            if d_in is None:
                dmax = 10.0 if (sc.name == "SMa" and rx.building == "residential") else sc.d_in_max
                if self.o2i_max_depth is not None:
                    dmax = float(self.o2i_max_depth)
                if hasattr(sc, "draw_d_in"):     # e.g. TR 36.873: U(0, 25 m)
                    d_in = sc.draw_d_in(o2i_rng, dmax, self.fc_ghz)
                else:
                    d_in = float(min(o2i_rng.uniform(0, dmax), o2i_rng.uniform(0, dmax)))
        else:
            d_in = 0.0
        d2d_out0 = max(d2d[0] - d_in, 0.0)
        p_los = float(sc.los_probability(d2d_out0, h_ut[0], h_bs=h_bs[0]))
        g = self._draw(("los",), tx, sc.los_corr_dist, P[0], Ptx[0])
        los = bool(_norm_cdf(g) < p_los)
        if self.scene is not None and not indoor and not sc.indoor:
            los = bool(self.scene.is_los(Ptx[0], P[0]))   # LOS state from the map geometry
        if force_state is not None and not indoor:
            if force_state not in ("LOS", "NLOS"):
                raise ValueError("force_state must be 'LOS' or 'NLOS'")
            los = force_state == "LOS"
        state = "O2I" if indoor else ("LOS" if los else "NLOS")
        # a LOS link may have a sub-state with its own table and extra loss
        # (TR 37.885 NLOSv: LOS path blocked by vehicles)
        pstate, extra_loss = state, 0.0
        if state == "LOS" and hasattr(sc, "los_substate"):
            pstate, extra_loss = sc.los_substate(float(d3d[0]), float(h_ut[0]), float(h_bs[0]), rng)
        # above 100 GHz the LSP tables are held at their 100 GHz values
        params = sc.link_params(pstate, min(self.fc_ghz, 100.0), float(d2d[0]), float(h_ut[0]),
                                float(h_bs[0]), outdoor_los=los)
        params = self._cluster_count(params, state, rng)
        if self.spread_matching is not None:
            params = dataclasses.replace(params, extra=dict(params.extra or {},
                                                            matched=bool(self.spread_matching)))

        xi = np.stack([self._draw(("lsp", state, n), tx, params.corr_dist[n], P, Ptx)
                       for n in LSP_NAMES], axis=-1)
        x = xi @ psd_sqrt(params.corr).T  # (T, 7)
        lsp = {}
        for i, n in enumerate(LSP_NAMES[2:], start=2):
            v = 10 ** (params.mu[n] + params.sigma[n] * x[0, i])
            if n in ("ASD", "ASA"):
                v = min(v, 104.0)
            if n in ("ZSD", "ZSA"):
                v = min(v, 52.0)
            lsp[n] = float(v)
        # measured scenarios may keep a weak direct path in NLOS ("nlos_k")
        has_k = state == "LOS" or bool((params.extra or {}).get("nlos_k"))
        lsp["K"] = float(params.mu["K"] + params.sigma["K"] * x[0, 1]) if has_k else -np.inf
        k_db = params.mu["K"] + params.sigma["K"] * x[:, 1] if has_k and self.k_profile else None
        rho = (params.extra or {}).get("xpr_corr")
        if rho is not None and np.any(np.asarray(rho)[:7]):   # XPR correlated with the other LSPs
            r = np.asarray(rho, dtype=float)[_XPR_ORDER]
            a = np.linalg.pinv(params.corr) @ r
            g8 = self._draw(("lsp", state, "XPR"), tx,
                            max(float(params.extra.get("xpr_lambda") or 50.0), 1e-3), P[0], Ptx[0])
            q = float(a @ r)       # above 1 when the table's correlations contradict each other
            v = float(a @ x[0]) / max(np.sqrt(q), 1.0) + \
                np.sqrt(max(1.0 - q, 0.0)) * float(np.ravel(g8)[0])
            lsp["XPR"] = float(params.xpr_mu + params.xpr_sigma * v)

        u_env = rng.random(2)
        if hasattr(sc, "pathloss_xy"):     # street-grid laws need both distances, not only d_2D
            pl, sf_sigma = sc.pathloss_xy(d[:, 0], d[:, 1], d3d, h_bs, h_ut, self.fc_ghz, los)
        else:
            pl, sf_sigma = sc.pathloss(d2d, d3d, h_bs, h_ut, self.fc_ghz, los, u_env=u_env)
        if indoor and getattr(sc, "o2i_sf_sigma", None):
            sf_sigma = sc.o2i_sf_sigma
        pl = pl + extra_loss
        sf = sf_sigma * x[:, 0]
        if self.use_3gpp_baseline:  # large-scale parameters frozen at the reference position
            pl = np.full_like(np.asarray(pl, dtype=float), np.asarray(pl).ravel()[0])
            sf = np.full_like(sf, sf[0])
        lsp["SF"] = float(sf[0])
        loss = pl - sf  # SF is a power gain: positive SF means a stronger link
        if indoor:
            model = rx.o2i_model
            if model is not None and model not in sc.o2i_models:
                raise ValueError(f"{sc.name} supports the O2I models {sc.o2i_models}")
            own = None
            if hasattr(sc, "o2i_loss_db"):       # scenario-specific O2I loss (None: TR 38.901)
                own = sc.o2i_loss_db(self.fc_ghz, d_in, o2i_rng, rx, los=los,
                                     elevation_deg=float(np.rad2deg(np.arctan2(
                                         abs(h_bs[0] - h_ut[0]), max(d2d[0], 1e-9)))))
            if own is not None:
                loss = loss + own
            else:
                if model is None and self.o2i_low_loss is not None:
                    # low- or high-loss building: the same for neighbours and for all sites
                    u = _norm_cdf(self.fields.get(("o2i-building",), self.o2i_corr_dist)(P[0]))
                    model = "low" if float(np.ravel(u)[0]) < self.o2i_low_loss else "high"
                loss = loss + o2i_loss(self.fc_ghz, rx.high_loss, d_in, o2i_rng,
                                       release=getattr(sc, "release", 19), model=model)
        elif bel:
            el = float(np.rad2deg(np.arctan2(h_bs[0] - h_ut[0], d2d[0])))
            loss = loss + sc.entry_loss(self.fc_ghz, el, rng, thermally_efficient=rx.high_loss)
        elif rx.in_car is not None:
            loss = loss + car_loss(rng, rx.in_car == "metallized")
        return dict(state=state, los=los, params=params, lsp=lsp, loss_db=np.asarray(loss),
                    pathloss_db=np.asarray(pl), d2d=d2d, d3d=d3d, d2d_in=d_in, p_los=p_los,
                    o2i=indoor, substate=pstate, extra_loss_db=extra_loss, k_db=k_db, sf_db=sf)

    def _cluster_count(self, params: LinkParams, state: str, rng) -> LinkParams:
        """Apply the number-of-clusters variability model (Sec. 7.6.15)."""
        nc = self.n_clusters
        if nc is None:
            return params
        rng_n = np.random.default_rng(rng.integers(2 ** 63))
        rngs = self.scenario.cluster_range.get(state)
        if isinstance(nc, (int, np.integer)):
            n = int(nc)
        elif rngs is None:
            raise ValueError(f"TR 38.901 Table 7.6.15-1 gives no cluster range for "
                             f"{self.scenario.name} {state}")
        elif nc == "random":
            n = int(rng_n.integers(rngs[0], rngs[1] + 1))
        else:
            n = int(nc(state, rngs, rng_n))
        if n < 1:
            raise ValueError("the number of clusters must be at least 1")
        return dataclasses.replace(params, n_clusters=n)

    # ------------------------------------------------------------------ #
    def run(self, tx: Transmitter, rx: Receiver, segment_length: float | None = 20.0,
            overlap: float = 0.5, max_chunk: int = 4_000_000,
            transition: str = "crossfade") -> Channel:
        """Generate the channel between ``tx`` and ``rx`` over the whole track.

        Tracks longer than 1.5 x ``segment_length`` metres are split into
        segments. Each segment draws its own LOS state, large-scale parameters
        and clusters at its start position (spatially consistent through the
        random fields), and consecutive segments are cross-faded over
        ``overlap x segment_length`` metres so the channel changes smoothly,
        e.g. when the user walks from LOS into NLOS. ``segment_length=None``
        disables segmentation.

        ``transition`` chooses how the paths of two segments replace each other:
        ``"crossfade"`` fades all of them over the whole overlap; ``"paired"`` lets
        clusters die and appear one after the other, each new path replacing an old one
        of similar power (see :func:`merge_segments`).

        When the simulation was made with several carriers (``fc=[...]``), the result is a
        list with one channel per carrier, as from :meth:`run_multifrequency`.
        """
        if self.frequencies is not None:
            return self.run_multifrequency(tx, rx, self.frequencies, segment_length=segment_length,
                                           overlap=overlap, max_chunk=max_chunk, transition=transition)
        plan = self._plan(tx, rx, segment_length, overlap)
        outs = [self._plan_segment(tx, rx, plan, k, max_chunk) for k in range(len(plan))]
        if len(outs) == 1:
            return outs[0]
        ch = _merge(outs, plan, 0, rx.track.n_snapshots, transition, self._pair_seed(tx, rx))
        ch.times, ch.rx_positions, ch.tx_position = rx.track.times, rx.track.positions, tx.position
        return ch

    def stream(self, tx: Transmitter, rx: Receiver, segment_length: float | None = 20.0,
               overlap: float = 0.5, max_chunk: int = 4_000_000, transition: str = "crossfade"):
        """Generate a long track piece by piece.

        Yields one :class:`Channel` per segment, from the start of the segment to the
        start of the next one, with the cross-fades already applied. The pieces hold the
        same samples as :meth:`run`, but only two segments are in memory at a time, so tracks
        of any length can be written to disk or fed to a receiver as they come. The
        number of paths may differ between pieces.
        """
        plan = self._plan(tx, rx, segment_length, overlap)
        prev = None
        for k in range(len(plan)):
            cur = self._plan_segment(tx, rx, plan, k, max_chunk)
            if len(plan) == 1:
                yield cur
                return
            a = int(plan[k]["idx"][0])
            b = int(plan[k + 1]["idx"][0]) if k + 1 < len(plan) else rx.track.n_snapshots
            first = max(k - 1, 0)
            outs = [cur] if prev is None else [prev, cur]
            ch = _merge(outs, plan[first:k + 1], a, b, transition, self._pair_seed(tx, rx), first)
            ch.times, ch.rx_positions = rx.track.times[a:b], rx.track.positions[a:b]
            ch.tx_position = tx.position
            yield ch
            prev = cur

    def _pair_seed(self, tx, rx) -> list:
        return [0 if self.seed is None else self.seed, zlib.crc32(key_text(tx.key).encode()),
                zlib.crc32(key_text(tuple(np.round(rx.track.positions[0], 3))).encode()), 77]

    def _plan(self, tx, rx, segment_length, overlap) -> list:
        """Segments of a track: snapshots ``idx``, fade variables ``u_in``/``u_out`` (0 to 1
        over the overlap with the previous/next segment, or None), scenario and state."""
        T = rx.track.n_snapshots
        P = rx.track.positions
        Ptx = tx.positions(T)
        if self.use_3gpp_baseline:
            moved = max(np.ptp(P, axis=0).max(), np.ptp(Ptx, axis=0).max()) if T > 1 else 0.0
            if moved > 10.0:
                warnings.warn("the 3GPP baseline model is meant for movements up to about 10 m; "
                              f"this track spans {moved:.0f} m", UserWarning, stacklevel=3)
        if getattr(self.scenario, "slant_path", False):
            # NTN: the LSPs live at the user, and the platform's motion only changes the
            # elevation; start a new segment every 5 deg of elevation change (Tables 6.7.2
            # are given every 10 deg) or every segment_length metres the user travels.
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            d = Ptx - P
            el = np.rad2deg(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
            s = s + (segment_length or 0.0) / 5.0 * np.concatenate(
                [[0.0], np.cumsum(np.abs(np.diff(el)))])
        else:
            rel = P - Ptx  # segmentation by distance travelled relative to the TX
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rel, axis=0), axis=1))])
        user = rx.track.segments
        if user and len(user) > 1:   # segments (and scenarios) given on the track
            starts = s[[d["index"] for d in user]]
            ends = np.append(starts[1:], s[-1])
            ovls = overlap * np.maximum(ends[1:] - starts[1:], 1e-9)   # per boundary
            specs = user
        elif segment_length is None or s[-1] <= 1.5 * segment_length:
            spec = (user or [{}])[0]
            return [dict(idx=np.arange(T), u_in=None, u_out=None, scenario=spec.get("scenario"),
                         state=spec.get("state"))]
        else:
            starts = np.arange(0.0, s[-1] - 0.5 * segment_length, segment_length)
            ovls = np.full(max(len(starts) - 1, 0), overlap * segment_length)
            specs = [(user or [{}])[0]] * len(starts)
        plan = []
        for k, s0 in enumerate(starts):
            s1 = starts[k + 1] + ovls[k] if k + 1 < len(starts) else s[-1] + 1e-9
            idx = np.flatnonzero((s >= s0 - 1e-9) & (s <= s1))
            u_in = np.clip((s[idx] - s0) / ovls[k - 1], 0, 1) if k > 0 else None
            u_out = np.clip((s[idx] - starts[k + 1]) / ovls[k], 0, 1) \
                if k + 1 < len(starts) else None
            plan.append(dict(idx=idx, u_in=u_in, u_out=u_out, scenario=specs[k].get("scenario"),
                             state=specs[k].get("state")))
        return plan

    def _plan_segment(self, tx, rx, plan, k, max_chunk) -> Channel:
        rng = self._link_rng(tx, rx) if k == 0 else self._segment_rng(tx, rx, k)
        sim = self._segment_sim(plan[k]["scenario"])
        ch = sim._segment(tx, rx, plan[k]["idx"], rng, max_chunk,
                          force_state=plan[k]["state"])["channel"]
        idx = plan[k]["idx"]
        ch.segments = [dict(start=int(idx[0]), stop=int(idx[-1]) + 1, state=ch.state, lsp=ch.lsp,
                            weight=np.ones(idx.size), scenario=sim.scenario.name)]
        return ch

    def sf_profile(self, tx: Transmitter, rx: Receiver, state: str | None = None) -> dict:
        """Shadow fading, K-factor and loss at every snapshot of a track:
        ``distance`` [m], ``SF`` [dB], ``K`` [dB] (-inf without a direct path) and
        ``loss`` [dB], for the state at the start of the track (or ``state``)."""
        sim = copy.copy(self)
        sim.k_profile = True
        if state is None and rx.track.segments:
            state = rx.track.segments[0].get("state")
        ls = sim.large_scale(tx, rx, force_state=state)
        T = rx.track.n_snapshots
        k = np.full(T, -np.inf) if ls["k_db"] is None else np.asarray(ls["k_db"], dtype=float)
        return dict(distance=rx.track.distances, SF=np.asarray(ls["sf_db"], dtype=float), K=k,
                    loss=np.asarray(ls["loss_db"], dtype=float), state=ls["state"])

    def run_multifrequency(self, tx: Transmitter, rx: Receiver, frequencies,
                           method: str = "3gpp", anchor_fc: float | None = None, **kw):
        """Channels of one link at several carriers with shared randomness.

        All carriers use the same LOS state, the same random fields and the
        same large-scale draws (TR 38.901 Sec. 7.6.5). ``method="3gpp"``
        reuses the random draws of Steps 5-7, so delays and angles scale with
        the frequency-dependent spreads while the scatterers stay put.
        ``method="alternative"`` uses the alternative channel generation
        method of Sec. 7.6.5.1: delays and angles come from the spreads at
        ``anchor_fc`` (default: the lowest frequency) and are identical at
        every carrier; only cluster powers (and per-cluster shadowing, ray
        coupling, XPR and phases) differ. Returns a list of :class:`Channel`.
        """
        if method not in ("3gpp", "alternative"):
            raise ValueError("method must be '3gpp' or 'alternative'")
        frequencies = [float(f) for f in np.atleast_1d(frequencies)]
        if method == "alternative" and anchor_fc is None:
            anchor_fc = min(frequencies)
        out = []
        for f in frequencies:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ExtrapolationWarning)
                sim = Simulation(self.scenario, fc=f, seed=self.seed,
                                 spherical_waves=self.spherical_waves,
                                 atmosphere=self.atmosphere, visibility=self.visibility,
                                 n_clusters=self.n_clusters, near_field=self.near_field,
                                 polarization_variability=self.polarization_variability,
                                 faraday_rotation=self.faraday_rotation,
                                 use_3gpp_baseline=self.use_3gpp_baseline,
                                 absolute_delays=self.absolute_delays,
                                 random_initial_phase=self.random_initial_phase,
                                 sample_density=self.sample_density,
                                 autocorrelation=self.autocorrelation,
                                 n_sinusoids=self.n_sinusoids, sos_dims=self.sos_dims,
                                 ssf_consistency=self.ssf_consistency,
                                 absolute_toa=self.absolute_toa,
                                 subpath_method=self.subpath_method, bandwidth=self.bandwidth,
                                 drifting=self.drifting,
                                 scatterer_min_distance=self.scatterer_min_distance,
                                 ground_reflection=self.ground_reflection,
                                 polarization=self.polarization,
                                 anchor_fc=anchor_fc if method == "alternative" else self.anchor_fc,
                                 link_consistency=self.link_consistency, k_profile=self.k_profile,
                                 element_delays=self.element_delays,
                                 spread_matching=self.spread_matching,
                                 o2i_low_loss=self.o2i_low_loss, o2i_corr_dist=self.o2i_corr_dist,
                                 o2i_shared=self.o2i_shared, o2i_max_depth=self.o2i_max_depth)
            sim.fields = self.fields
            out.append(sim.run(tx, rx, **kw))
        return out

    def _segment_rng(self, tx, rx, k):
        keys = [zlib.crc32(key_text(tx.key).encode()),
                zlib.crc32(key_text(tuple(np.round(rx.track.positions[0], 3))).encode()),
                zlib.crc32(rx.name.encode()), 1000 + k]
        return np.random.default_rng(np.random.SeedSequence(
            [0 if self.seed is None else self.seed] + keys))

    def _segment_sim(self, scenario):
        """Simulation used for a track segment (``self``, or a copy with another
        scenario and its own random fields)."""
        if scenario is None:
            return self
        key = scenario if isinstance(scenario, str) else id(scenario)
        cache = self.__dict__.setdefault("_scenario_sims", {})
        if key not in cache:
            sim = copy.copy(self)
            release = self.release      # the 3GPP release asked for, or that of the simulation's own scenario
            if release is None and self.scenario.selectable_release:
                release = self.scenario.release
            sim.scenario = get_scenario(scenario, release)
            seed = None if self.seed is None else (int(self.seed) * 1000003
                                                   + zlib.crc32(str(key).encode())) % (2 ** 31)
            sim.fields = FieldBank(seed, self.autocorrelation, self.n_sinusoids, self.sos_dims)
            sim._scenario_sims, sim._anchor_sim = {}, None
            cache[key] = sim
        return cache[key]

    def _segment(self, tx: Transmitter, rx: Receiver, idx, rng, max_chunk,
                 force_state: str | None = None) -> dict:
        ls = self.large_scale(tx, rx, rng, idx, force_state=force_state)
        cl = self._clusters(tx, rx, idx, rng, ls)
        geo = self._scatterers(tx, rx, idx, rng, cl)
        return dict(channel=self._coefficients(tx, rx, idx, rng, ls, cl, geo, max_chunk), ls=ls)

    def _clusters(self, tx: Transmitter, rx: Receiver, idx, rng, ls) -> ClusterSet:
        """Small-scale parameters of one link at its first snapshot."""
        params: LinkParams = ls["params"]
        moving_tx = tx.moving
        p0 = rx.track.positions[idx[0]]
        t0p = tx.positions(rx.track.n_snapshots)[idx[0]]
        dvec = t0p - p0
        los_angles = _los_angles(dvec)
        cl_rng, full = rng, False
        if self.ssf_consistency:   # TR 38.901 Sec. 7.6.3.1: spatially consistent SSF draws
            from .consistency import ssf_corr_dist
            from .random_fields import SpatialRNG
            lam = ssf_corr_dist(self.scenario, ls["state"])
            if lam:
                both = self._both_ends(tx)
                key = ("ssf", ls["state"]) if both else ("ssf", tx.key, ls["state"])
                cl_rng = SpatialRNG(self.fields, key, p0, lam, rng,
                                    pos_b=t0p if both or moving_tx else None)
                full = True
        wb = None
        if (self.subpath_method or (params.extra or {}).get("subpath_method")) == "wideband":
            lam0 = wavelength(self.fc)
            ep = np.asarray(tx.array.with_fc(self.fc).element_positions(), dtype=float)
            d_h = float(np.ptp(np.hypot(ep[:, 0], ep[:, 1]))) if ep.shape[0] > 1 else 0.0
            d_v = float(np.ptp(ep[:, 2])) if ep.shape[0] > 1 else 0.0
            wb = dict(bandwidth=self.bandwidth or 100e6, d_h=d_h, d_v=d_v, wavelength=lam0)
        return generate_clusters(params, ls["lsp"], ls["lsp"]["K"] > -np.inf, los_angles,
                                 ls["o2i"], cl_rng,
                                 polarization_variability=self.polarization_variability,
                                 random_phase=self.random_initial_phase,
                                 subpath_method=self.subpath_method, wideband=wb,
                                 full_draws=full, polarization=self.polarization,
                                 alt=self._alt_inputs(tx, rx, idx, rng, ls))

    def _scatterers(self, tx: Transmitter, rx: Receiver, idx, rng, cl) -> "Scatterers":
        """First- and last-bounce scatterers of every ray at the first snapshot."""
        p0 = rx.track.positions[idx[0]]
        t0p = tx.positions(rx.track.n_snapshots)[idx[0]]
        dvec = t0p - p0
        n, M = cl.aod.shape
        R = n * M
        uA0 = unit_vector(np.deg2rad(cl.zoa), np.deg2rad(cl.aoa)).reshape(R, 3)
        uD0 = unit_vector(np.deg2rad(cl.zod), np.deg2rad(cl.aod)).reshape(R, 3)
        tau_r = cl.ray_delays.reshape(R)
        d0 = np.linalg.norm(dvec)
        L = d0 + SPEED_OF_LIGHT * tau_r
        rmin = self.scenario.r_min_scatterer
        r = np.clip((L ** 2 - d0 ** 2) / (2 * np.maximum(L - uA0 @ dvec, 1e-9)), rmin, None)
        r_tx = np.clip((L ** 2 - d0 ** 2) / (2 * np.maximum(L + uD0 @ dvec, 1e-9)), rmin, None)
        if self.near_field == "3gpp":
            # TR 38.901 Rel-19 Sec. 7.6.13: d1 = s_TRP * L at the TRP (TX), d2 = s_UE * L at the
            # UT; s = 1 for the k1 strongest clusters, else s_TRP ~ Beta(a, b), s_UE = 1 - s_TRP.
            k1, a_b, b_b = NEAR_FIELD_TABLE[_nf_key(self.scenario.table_name or self.scenario.name)]
            nrng = np.random.default_rng(rng.integers(2 ** 63))
            s_trp = nrng.beta(a_b, b_b, size=n)
            s_ue = 1.0 - s_trp
            strong = np.argsort(cl.powers)[::-1][:k1]
            s_trp[strong] = 1.0
            s_ue[strong] = 1.0
            r_tx = np.maximum(np.repeat(s_trp, M) * L, 1.0)
            r = np.maximum(np.repeat(s_ue, M) * L, 1.0)
        if self.drifting == "multi" and self.near_field != "3gpp" and not self.use_3gpp_baseline:
            from .drifting import multi_bounce
            dmin = self.scatterer_min_distance or rmin
            r, r_tx, _c, single = multi_bounce(p0, t0p, uA0, uD0, L, dmin)
            if np.any(single):  # single-bounce fallback: FBS = LBS, departure direction follows
                lbs = p0[None] + r[single, None] * uA0[single]
                v_s = lbs - t0p[None]
                uD0 = uD0.copy()
                uD0[single] = v_s / np.linalg.norm(v_s, axis=1, keepdims=True)
        return Scatterers(last_bounce=p0[None] + r[:, None] * uA0,
                          first_bounce=t0p[None] + r_tx[:, None] * uD0, length=L)

    def _coefficients(self, tx: Transmitter, rx: Receiver, idx, rng, ls, cl, geo,
                      max_chunk: int = 4_000_000, ground="auto") -> Channel:
        """Coefficients and delays along the snapshots ``idx`` from the large-scale
        parameters ``ls``, the clusters ``cl`` and the scatterers ``geo``."""
        T_all = rx.track.n_snapshots
        P = rx.track.positions[idx]
        Ptx = tx.positions(T_all)[idx]
        T = len(P)
        moving_tx = tx.moving
        p0, t0p = P[0], Ptx[0]
        dvec = t0p - p0
        los_angles = _los_angles(dvec)
        lam = wavelength(self.fc)
        k0 = 2 * np.pi / lam
        tx_arr: AntennaArray = tx.array.with_fc(self.fc)
        rx_arr: AntennaArray = rx.array.with_fc(self.fc)
        R_tx = rotation_matrix(*tx.orientations(T_all)[idx].T)   # (T, 3, 3)
        R_rx = rotation_matrix(*rx.track.orientations[idx].T)    # (T, 3, 3)
        E_tx = tx_arr.positions_gcs(R_tx)                        # (T, S, 3)
        E_rx = rx_arr.positions_gcs(R_rx)                        # (T, U, 3)
        U, S = rx_arr.n_elements, tx_arr.n_elements

        # ---- NLOS rays: scatterer geometry ---------------------------------
        n, M = cl.aod.shape
        R = n * M
        d0 = np.linalg.norm(dvec)
        scat, scat_tx = geo.last_bounce, geo.first_bounce
        length = geo.path_length(p0, t0p)
        r = np.linalg.norm(scat - p0, axis=1)
        r_tx = np.linalg.norm(scat_tx - t0p, axis=1)
        uA0 = (scat - p0) / np.maximum(r, 1e-9)[:, None]
        uD0 = (scat_tx - t0p) / np.maximum(r_tx, 1e-9)[:, None]
        group = cl.ray_group.reshape(R)
        k_lin = cl.k_factor
        f_los, f_nlos = _ricean_split(k_lin)
        amp_r = np.sqrt(cl.ray_powers().reshape(R)) * np.sqrt(f_nlos)
        if cl.jones is not None:  # geometric polarization: complete Jones matrix per ray
            ph = cl.jones.reshape(R, 4)
            ik = np.ones(R)
        else:
            ph = np.exp(1j * cl.phases.reshape(R, 4))
            ik = 1.0 / np.sqrt(cl.xpr.reshape(R))
        if cl.eta is not None:  # polarization power variability (Sec. 7.6.16)
            ph = ph * np.sqrt(cl.eta.reshape(R, 4))

        if self.faraday_rotation:  # TR 38.811 eq. (6.8-1): F_r post-multiplies the TX field
            psi = np.deg2rad(108.0 / self.fc_ghz ** 2)
            c_f, s_f = np.cos(psi), np.sin(psi)

            def tx_field(u, Rt):
                a, b = tx_arr.field_gcs(u, Rt)
                return c_f * a - s_f * b, s_f * a + c_f * b
        else:
            tx_field = tx_arr.field_gcs

        def tx_terms(uD, Rt, Et, origin=None, rt=None):
            ftt, ftp = tx_field(uD, Rt)
            if self.spherical_waves and not self.use_3gpp_baseline:  # exact distance from each TX element to its scatterer
                if origin.ndim == 1:                                  # static TX
                    de = np.linalg.norm(scat_tx[:, None] - (origin + Et)[None], axis=-1)
                else:                                                 # moving: (t, R, S)
                    pe = origin[:, None] + Et                         # (t, S, 3)
                    de = np.linalg.norm(scat_tx[None, :, None] - pe[:, None], axis=-1)
                tx_ph = np.exp(-1j * k0 * (de - rt[..., None]))
            else:
                tx_ph = np.exp(1j * k0 * np.einsum("...rk,...sk->...rs", uD, Et))
            g_t = (ph[:, 0, None] * ftt + ik[:, None] * ph[:, 1, None] * ftp) * tx_ph
            g_p = (ik[:, None] * ph[:, 2, None] * ftt + ph[:, 3, None] * ftp) * tx_ph
            return g_t, g_p

        if not moving_tx:
            g_t0, g_p0 = tx_terms(uD0, R_tx[0], E_tx[0], t0p, r_tx)  # (R, S)

        n_p = cl.n_paths + (1 if k_lin > 0 else 0)
        off = 1 if k_lin > 0 else 0
        coeff = np.zeros((T, U, S, n_p), dtype=complex)
        delays = np.zeros((T, n_p))
        extra_rx = np.zeros((T, U, n_p)) if self.element_delays else None
        extra_tx = np.zeros((T, S, n_p)) if self.element_delays else None
        members = [np.flatnonzero(group == p) for p in range(cl.n_paths)]

        per_t = R * (U * (3 if self.spherical_waves else 1) + (S if moving_tx else 0))
        step = max(1, int(max_chunk // max(per_t, 1)))
        for t0 in range(0, T, step):
            ts = slice(t0, min(T, t0 + step))
            v = scat[None] - P[ts, None, :]                # (t, R, 3)
            dist = np.linalg.norm(v, axis=-1)
            uA = v / dist[..., None]
            drift = dist - r[None]                         # path length change, RX side
            if self.use_3gpp_baseline:  # fixed angles, phases rotate with the Doppler shift
                uA = np.broadcast_to(uA0[None], uA.shape)
                drift = -np.einsum("rk,tk->tr", uA0, P[ts] - p0)
                if moving_tx:
                    drift = drift - np.einsum("rk,tk->tr", uD0, Ptx[ts] - t0p)
                    g_t, g_p = tx_terms(np.broadcast_to(uD0[None], (len(P[ts]), R, 3)),
                                        R_tx[ts, None], E_tx[ts], Ptx[ts], r_tx[None])
                    sub = "tru,trs->tus"
                else:
                    g_t, g_p = g_t0, g_p0
                    sub = "tru,rs->tus"
            elif moving_tx:
                vt = scat_tx[None] - Ptx[ts, None, :]
                dist_t = np.linalg.norm(vt, axis=-1)
                drift = drift + dist_t - r_tx[None]
                g_t, g_p = tx_terms(vt / dist_t[..., None], R_tx[ts, None], E_tx[ts],
                                    Ptx[ts], dist_t)
                sub = "tru,trs->tus"
            else:
                g_t, g_p = g_t0, g_p0
                sub = "tru,rs->tus"
            frt, frp = rx_arr.field_gcs(uA, R_rx[ts, None])   # (t, R, U)
            if self.spherical_waves:
                du = np.linalg.norm(v[:, :, None, :] - E_rx[ts, None], axis=-1)
                rx_ph = np.exp(-1j * k0 * (du - dist[..., None]))
            else:
                rx_ph = np.exp(1j * k0 * np.einsum("trk,tuk->tru", uA, E_rx[ts]))
            common = (amp_r[None] * np.exp(-1j * k0 * drift))[..., None] * rx_ph
            a_t = frt * common
            a_p = frp * common
            for p, ids in enumerate(members):
                gt = g_t[:, ids] if moving_tx else g_t[ids]
                gp = g_p[:, ids] if moving_tx else g_p[ids]
                coeff[ts, :, :, p + off] = (np.einsum(sub, a_t[:, ids], gt)
                                            + np.einsum(sub, a_p[:, ids], gp))
                dd = 0.0 if self.use_3gpp_baseline else drift[:, ids]  # baseline: fixed delays
                delays[ts, p + off] = (length[ids][None] + dd).mean(axis=1) / SPEED_OF_LIGHT
                if extra_rx is not None:     # path length changes across the two arrays
                    e_r = (du - dist[..., None]) if self.spherical_waves else \
                        -np.einsum("trk,tuk->tru", uA[:, ids], E_rx[ts])
                    if self.spherical_waves:
                        e_r = e_r[:, ids]
                    extra_rx[ts, :, p + off] = e_r.mean(axis=1)
                    if moving_tx and not self.use_3gpp_baseline:
                        u_t = vt[:, ids] / dist_t[:, ids, None]
                    else:
                        u_t = np.broadcast_to(uD0[None, ids], (len(P[ts]), len(ids), 3))
                    extra_tx[ts, :, p + off] = -np.einsum("trk,tsk->ts", u_t, E_tx[ts]) / len(ids)

        # ---- LOS path -------------------------------------------------------
        if k_lin > 0:
            v = Ptx - P                                      # (T, 3)
            dist = np.linalg.norm(v, axis=1)
            uA = v / dist[:, None]
            if self.use_3gpp_baseline:  # LOS direction fixed, Doppler phase only
                u0 = dvec / np.linalg.norm(dvec)
                uA = np.broadcast_to(u0, v.shape)
                dist = d0 + np.einsum("k,tk->t", u0, (Ptx - t0p) - (P - p0))
            frt, frp = rx_arr.field_gcs(uA, R_rx)            # (T, U)
            ftt_l, ftp_l = tx_field(-uA, R_tx)               # (T, S)
            pol = frt[:, :, None] * ftt_l[:, None] - frp[:, :, None] * ftp_l[:, None]
            if self.spherical_waves and not self.use_3gpp_baseline:
                pt = Ptx[:, None, None] + E_tx[:, None]                   # (T,1,S,3)
                pr = P[:, None, None] + E_rx[:, :, None]                  # (T,U,1,3)
                phase = np.exp(-1j * k0 * np.linalg.norm(pt - pr, axis=-1))
            else:
                phase = (np.exp(-1j * k0 * dist)[:, None, None]
                         * np.exp(1j * k0 * np.einsum("tk,tuk->tu", uA, E_rx))[:, :, None]
                         * np.exp(1j * k0 * np.einsum("tk,tsk->ts", -uA, E_tx))[:, None, :])
            coeff[..., 0] = np.sqrt(f_los) * pol * phase
            delays[:, 0] = (d0 if self.use_3gpp_baseline else dist) / SPEED_OF_LIGHT
            if extra_rx is not None:
                extra_rx[..., 0] = np.linalg.norm(v[:, None] - E_rx, axis=-1) - \
                    np.linalg.norm(v, axis=1)[:, None]
                extra_tx[..., 0] = np.linalg.norm(v[:, None] + E_tx, axis=-1) - \
                    np.linalg.norm(v, axis=1)[:, None]

        # ---- spatial non-stationarity at the TX array -----------------------
        if self.visibility is not None and cl.n_paths:
            vrng = np.random.default_rng(rng.integers(2 ** 63))
            if hasattr(self.visibility, "factors"):     # TR 38.901 Rel-19 stochastic model
                p_db = 10 * np.log10(np.maximum(cl.powers / (k_lin + 1.0), 1e-30))
                if k_lin > 0:
                    p_db = np.concatenate([[10 * np.log10(k_lin / (k_lin + 1.0))], p_db])
                alpha = self.visibility.factors(tx_arr, p_db, self.scenario.table_name or self.scenario.name, vrng)
                path_cluster = np.zeros(cl.n_paths, dtype=int)
                for c in range(n):
                    g = np.unique(cl.ray_group[c])
                    path_cluster[g[g >= 0]] = c
                amp = np.sqrt(alpha)                                   # (clusters(+LOS), S)
                coeff[..., off:] *= amp[path_cluster + off].T[None, None]
                if k_lin > 0:
                    coeff[..., 0] *= amp[0][None, None]
            else:
                vis = self.visibility.mask(tx_arr, cl.n_paths, vrng)
                coeff[..., off:] *= vis.T[None, None]          # (S, paths)
        # ---- explicit ground reflection, TR 38.901 Sec. 7.6.8 -------------
        if ground == "auto":
            ground = self._ground_permittivity(tx, rx, P[0], Ptx[0])
        gr_eps = ground if k_lin > 0 else None
        if gr_eps is not None:
            g_coeff, g_delay, g_ang = self._ground_path(P, Ptx, R_rx, R_tx, E_rx, E_tx, rx_arr,
                                                        tx_field, gr_eps, k0)
            coeff = np.concatenate([coeff, (np.sqrt(f_los) * g_coeff)[..., None]], axis=-1)
            delays = np.concatenate([delays, g_delay[:, None]], axis=-1)
            if extra_rx is not None:
                mirror = np.array([1.0, 1.0, -1.0])
                ur, ut = Ptx * mirror - P, P * mirror - Ptx
                d_r = np.linalg.norm(ur, axis=1)[:, None]
                extra_rx = np.concatenate([extra_rx, (np.linalg.norm(
                    ur[:, None] - E_rx, axis=-1) - d_r)[..., None]], axis=-1)
                extra_tx = np.concatenate([extra_tx, (np.linalg.norm(
                    ut[:, None] - E_tx, axis=-1) - d_r)[..., None]], axis=-1)
        if ls.get("k_db") is not None and k_lin > 0 and np.isfinite(k_lin):
            # K-factor along the track: the total power of the paths stays the same
            k_t = 10 ** (np.asarray(ls["k_db"], dtype=float) / 10)
            k_t = k_t * k_lin / k_t[0]
            direct = np.zeros(coeff.shape[-1], dtype=bool)
            direct[0] = True
            direct[n_p:] = True                       # the ground reflection follows the LOS path
            coeff *= np.where(direct[None], np.sqrt(k_t / (k_t + 1.0) / f_los)[:, None],
                              np.sqrt(1.0 / (k_t + 1.0) / f_nlos)[:, None])[:, None, None]
        if rx.element_loss_db is not None:
            el = np.asarray(rx.element_loss_db, dtype=float)
            if el.shape != (U,):
                raise ValueError(f"element_loss_db needs {U} values (one per RX element)")
            coeff *= (10 ** (-el / 20))[None, :, None, None]

        # ---- large-scale fading, gaseous absorption and port mapping ------
        coeff *= (10 ** (-ls["loss_db"] / 20))[:, None, None, None]
        if self.gamma_db_per_m > 0:  # each path is absorbed over its own length
            coeff *= (10 ** (-self.gamma_db_per_m * SPEED_OF_LIGHT * delays / 20))[:, None, None, :]
        W_tx, W_rx = tx_arr.port_weights(), rx_arr.port_weights()
        if W_tx is not None:
            coeff = np.einsum("tusp,sb->tubp", coeff, W_tx)
        if W_rx is not None:
            coeff = np.einsum("tusp,ua->tasp", coeff, W_rx)
        elem = None
        if extra_rx is not None:     # a port sees the power-weighted mean of its elements
            if W_tx is not None:
                w = np.abs(W_tx) ** 2
                extra_tx = np.einsum("tsp,sb->tbp", extra_tx, w / np.maximum(w.sum(0), 1e-30))
            if W_rx is not None:
                w = np.abs(W_rx) ** 2
                extra_rx = np.einsum("tup,ua->tap", extra_rx, w / np.maximum(w.sum(0), 1e-30))
            elem = (extra_rx[:, :, None] + extra_tx[:, None]) / SPEED_OF_LIGHT

        # ---- path metadata at the reference position ----------------------
        pw = np.array([cl.ray_powers().reshape(R)[ids].sum() for ids in members]) * f_nlos
        info = dict(
            power=pw,
            aoa=np.array([_circ_mean(cl.aoa.reshape(R)[ids]) for ids in members]),
            aod=np.array([_circ_mean(cl.aod.reshape(R)[ids]) for ids in members]),
            zoa=np.array([cl.zoa.reshape(R)[ids].mean() for ids in members]),
            zod=np.array([cl.zod.reshape(R)[ids].mean() for ids in members]),
            scatterers=scat, first_bounce=scat_tx,
        )
        if ls.get("substate", ls["state"]) != ls["state"]:   # e.g. TR 37.885 NLOSv
            info["substate"] = ls["substate"]
            info["extra_loss_db"] = ls.get("extra_loss_db", 0.0)
        if k_lin > 0:
            for key, val in (("power", f_los), ("aoa", los_angles["aoa"]),
                             ("aod", los_angles["aod"]), ("zoa", los_angles["zoa"]),
                             ("zod", los_angles["zod"])):
                info[key] = np.concatenate([[val], info[key]])
        if gr_eps is not None:
            info["power"] = np.concatenate([info["power"], [f_los * g_ang["power"]]])
            for key in ("aoa", "aod", "zoa", "zod"):
                info[key] = np.concatenate([info[key], [g_ang[key]]])
            info["ground_reflection"] = n_p        # column index of the ground path
            info["ground_permittivity"] = gr_eps
        if self.absolute_toa and ls["state"] != "LOS":
            # TR 38.901 Sec. 7.6.9: NLOS paths arrive later by a lognormal excess delay
            from .consistency import atoa_delay, atoa_params
            lam = atoa_params(self.scenario)["corr_dist"]
            g = float(np.ravel(self._draw(("atoa",), tx, lam, P[0], Ptx[0]))[0])
            delays = delays + atoa_delay(self.scenario, g)
            info["atoa_delay"] = atoa_delay(self.scenario, g)
        if not self.absolute_delays:  # LOS delay -> 0
            d_los = np.linalg.norm(Ptx - P, axis=1)
            if self.use_3gpp_baseline:  # delays are frozen: remove the first LOS delay only
                d_los = np.full_like(d_los, d_los[0])
            delays = delays - (d_los / SPEED_OF_LIGHT)[:, None]
        return Channel(coeff=coeff, delays=delays, fc=self.fc, times=rx.track.times[idx],
                       rx_positions=P, tx_position=t0p, state=ls["state"],
                       los=ls["los"], loss_db=ls["loss_db"], lsp=ls["lsp"],
                       path_info=info, clusters=cl,
                       element_delays=None if elem is None else delays[:, None, None] + elem)

    def _alt_inputs(self, tx, rx, idx, rng, ls):
        """Anchor-frequency spreads for TR 38.901 Sec. 7.6.5.1 (or None)."""
        if self.anchor_fc is None:
            return None
        if self._anchor_sim is None or self._anchor_sim.fields is not self.fields:
            a = copy.copy(self)
            a.fc, a.anchor_fc, a._anchor_sim = self.anchor_fc, None, None
            self._anchor_sim = a
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExtrapolationWarning)
            ls0 = self._anchor_sim.large_scale(tx, rx, copy.deepcopy(rng), idx,
                                               force_state=ls["state"])
        out = {k + "0": float(ls0["lsp"][k]) for k in ("DS", "ASD", "ASA", "ZSD", "ZSA")}
        out["key"] = int(round(self.fc / 1e3)) & 0x7FFFFFFF
        return out

    def _ground_permittivity(self, tx, rx, p0, t0p):
        """Complex relative permittivity of the ground for this link, or None."""
        g = self.ground_reflection
        if g is None:
            tab = getattr(self.scenario, "table", None)
            if tab is None or not float(tab("LOS").get("GR_enabled", 0) or 0):
                return None
            eps = float(tab("LOS").get("GR_epsilon", 0) or 0)
            g = complex(eps) if eps else "random"
        if g is False:
            return None
        if isinstance(g, (complex, float, int)) and not isinstance(g, bool):
            return complex(g)
        from .materials import get_material
        if isinstance(g, str) and g == "random":   # spatially consistent choice of ground type
            u = float(np.ravel(_norm_cdf(self._draw(("ground",), tx, 50.0, p0, t0p)))[0])
            g = ("very-dry-ground", "medium-dry-ground", "wet-ground")[min(int(u * 3), 2)]
        return get_material(g).permittivity(self.fc, warn=False)

    def _ground_path(self, P, Ptx, R_rx, R_tx, E_rx, E_tx, rx_arr, tx_field, eps, k0):
        """Ground-reflected path (eqs. 7.6-32 to 7.6-40), flat ground at z = 0."""
        img_rx = P * np.array([1.0, 1.0, -1.0])                 # receiver mirrored in the ground
        img_tx = Ptx * np.array([1.0, 1.0, -1.0])
        vt = img_rx - Ptx
        d_gr = np.linalg.norm(vt, axis=1)
        u_d = vt / d_gr[:, None]                                # TX -> reflection point
        vr = img_tx - P
        u_a = vr / np.linalg.norm(vr, axis=1)[:, None]          # RX -> reflection point
        d_3d = np.linalg.norm(Ptx - P, axis=1)
        cos_t = u_d[:, 2]                                       # cos(theta_GR,ZOD) <= 0
        root = np.sqrt(eps - (1.0 - cos_t ** 2) + 0j)
        r_par = (eps * cos_t + root) / (eps * cos_t - root)
        r_per = (cos_t + root) / (cos_t - root)
        frt, frp = rx_arr.field_gcs(u_a, R_rx)                  # (T, U)
        ftt, ftp = tx_field(u_d, R_tx)                          # (T, S)
        pol = (frt[:, :, None] * (r_par[:, None, None] * ftt[:, None])
               - frp[:, :, None] * (r_per[:, None, None] * ftp[:, None]))
        phase = (np.exp(-1j * k0 * d_gr)[:, None, None]
                 * np.exp(1j * k0 * np.einsum("tk,tuk->tu", u_a, E_rx))[:, :, None]
                 * np.exp(1j * k0 * np.einsum("tk,tsk->ts", u_d, E_tx))[:, None, :])
        coeff = (d_3d / d_gr)[:, None, None] * pol * phase
        za, aa = angles_of(u_a[:1])
        zd, ad = angles_of(u_d[:1])
        rr = 0.5 * abs(r_par[0]) ** 2 + 0.5 * abs(r_per[0]) ** 2
        ang = dict(aoa=float(np.rad2deg(aa[0])), zoa=float(np.rad2deg(za[0])),
                   aod=float(np.rad2deg(ad[0])), zod=float(np.rad2deg(zd[0])),
                   power=float(rr * (d_3d[0] / d_gr[0]) ** 2))
        return coeff, d_gr / SPEED_OF_LIGHT, ang

    def run_ris(self, tx: Transmitter, rx: Receiver, ris, include_direct: bool = True,
                **kw) -> Channel:
        """Channel with one or more reconfigurable intelligent surfaces.

        Each RIS adds one path (the coherent sum over its cells, computed with
        exact spherical distances; see :mod:`propagon.ris`) after the paths of
        the direct channel. ``include_direct=False`` returns the RIS paths
        only. Extra keyword arguments go to :meth:`run`.
        """
        surfaces = ris if isinstance(ris, (list, tuple)) else [ris]
        T = rx.track.n_snapshots
        Ptx, Prx = tx.positions(T), rx.track.positions
        R_tx = rotation_matrix(*tx.orientations(T).T)
        R_rx = rotation_matrix(*rx.track.orientations.T)
        tx_arr, rx_arr = tx.array.with_fc(self.fc), rx.array.with_fc(self.fc)
        E_tx, E_rx = tx_arr.positions_gcs(R_tx), rx_arr.positions_gcs(R_rx)
        k0 = 2 * np.pi / wavelength(self.fc)
        coeffs, delays = [], []
        for srf in surfaces:
            g, length = srf.cascade(Ptx, Prx, self.fc)                    # (T, M)
            p = srf.cell_positions()
            ut = p[None] - Ptx[:, None]
            ut /= np.linalg.norm(ut, axis=-1, keepdims=True)              # tx -> cell
            ua = p[None] - Prx[:, None]
            ua /= np.linalg.norm(ua, axis=-1, keepdims=True)              # rx -> cell
            ftt, ftp = tx_arr.field_gcs(ut, R_tx[:, None])                 # (T, M, S)
            frt, frp = rx_arr.field_gcs(ua, R_rx[:, None])                 # (T, M, U)
            at = np.exp(1j * k0 * np.einsum("tmk,tsk->tms", ut, E_tx))
            ar = np.exp(1j * k0 * np.einsum("tmk,tuk->tmu", ua, E_rx))
            h = (np.einsum("tm,tmu,tms->tus", g, frt * ar, ftt * at)
                 + np.einsum("tm,tmu,tms->tus", g, frp * ar, ftp * at))
            d = np.linalg.norm(srf.position - Ptx, axis=1) + np.linalg.norm(Prx - srf.position, axis=1)
            if self.gamma_db_per_m > 0:
                h *= (10 ** (-self.gamma_db_per_m * d / 20))[:, None, None]
            coeffs.append(h)
            if not self.absolute_delays:                                  # relative to the direct path, as in run()
                d = d - np.linalg.norm(Prx - Ptx, axis=1)
            delays.append(d / SPEED_OF_LIGHT)
        c_ris = np.stack(coeffs, -1)
        W_tx, W_rx = tx_arr.port_weights(), rx_arr.port_weights()
        if W_tx is not None:
            c_ris = np.einsum("tusp,sb->tubp", c_ris, W_tx)
        if W_rx is not None:
            c_ris = np.einsum("tusp,ua->tasp", c_ris, W_rx)
        d_ris = np.stack(delays, -1)
        if include_direct:
            ch = self.run(tx, rx, **kw)
            ch.coeff = np.concatenate([ch.coeff, c_ris], -1)
            ch.delays = np.concatenate([ch.delays, d_ris], -1)
        else:
            ch = Channel(coeff=c_ris, delays=d_ris, fc=self.fc, times=rx.track.times,
                         rx_positions=Prx, tx_position=tx.position, state="RIS", los=True,
                         loss_db=np.zeros(T), lsp={}, path_info={})
        ch.path_info = dict(ch.path_info, ris_paths=list(range(ch.coeff.shape[-1] - len(surfaces),
                                                                 ch.coeff.shape[-1])))
        return ch

    def run_many(self, txs, rxs, progress: bool = False, **kw):
        """Channels for every TX-RX pair: ``result[i_rx][i_tx]``.

        ``progress=True`` prints a progress bar on stderr; extra keyword
        arguments go to :meth:`run`.
        """
        total = len(txs) * len(rxs)
        out, done = [], 0
        for rx in rxs:
            row = []
            for tx in txs:
                row.append(self.run(tx, rx, **kw))
                done += 1
                if progress:
                    _progress(done, total)
            out.append(row)
        return out


def merge_segments(channels, overlap: int, transition: str = "paired", seed: int = 0) -> Channel:
    """Join channels of consecutive pieces of a track into one channel.

    The last ``overlap`` snapshots of each channel and the first ``overlap`` of the
    next one are the same instants; there the first channel fades out and the next one
    fades in. A direct path (column 0 of a LOS channel) is kept as one path.

    ``transition="paired"`` models the birth and death of clusters: the overlap is divided
    into as many intervals as the channels have paths in common, and in each interval one
    old path fades out while one new path fades in. Paths are paired by their power rank, so
    the total power changes little; the weakest paths of the richer channel, which
    have no partner, share these intervals. ``"crossfade"`` fades all paths over the
    whole overlap.
    """
    chs = list(channels)
    if not chs:
        raise ValueError("no channels")
    n = int(overlap)
    if n < 0 or any(c.n_snapshots <= n * (2 if 0 < k < len(chs) - 1 else 1)
                    for k, c in enumerate(chs)):
        raise ValueError("overlap must be shorter than every channel (half of the inner ones)")
    if len(chs) == 1:
        return chs[0].copy()
    if any(c.coeff.shape[1:3] != chs[0].coeff.shape[1:3] for c in chs):
        raise ValueError("channels must share antenna ports")
    plan, start = [], 0
    ramp = (np.arange(n) + 1.0) / (n + 1.0)
    for k, c in enumerate(chs):
        T = c.n_snapshots
        u_in = np.concatenate([ramp, np.ones(T - n)]) if k > 0 else None
        u_out = np.concatenate([np.zeros(T - n), ramp]) if k + 1 < len(chs) else None
        plan.append(dict(idx=np.arange(start, start + T), u_in=u_in, u_out=u_out))
        start += T - n
    total = start + n
    out = _merge(chs, plan, 0, total, transition, [int(seed)])
    out.times, out.rx_positions = np.zeros(total), np.zeros((total, 3))
    for p, c in zip(plan, chs):
        out.times[p["idx"]] = c.times
        out.rx_positions[p["idx"]] = c.rx_positions
    if np.ndim(chs[0].tx_position) == 2:
        out.tx_position = np.zeros((total, 3))
        for p, c in zip(plan, chs):
            out.tx_position[p["idx"]] = c.tx_position
    return out


def _has_direct(ch) -> bool:
    return ch.clusters.k_factor > 0 if ch.clusters is not None else bool(ch.los)


def _pair_ramps(p_old, p_new, u, seed):
    """Fade variables ``(T, n)`` of the old and new paths for a power-matched
    replacement, one pair after the other; ``u`` runs from 0 to 1 over the overlap."""
    n_o, n_n = p_old.size, p_new.size
    m = max(min(n_o, n_n), 1)
    slot = np.random.default_rng(np.random.SeedSequence(seed)).permutation(m)
    out = []
    for p in (p_old, p_new):
        rank = np.empty(p.size, dtype=int)
        rank[np.argsort(-p, kind="stable")] = np.arange(p.size)
        out.append(np.clip(u[:, None] * m - slot[rank % m][None], 0.0, 1.0))
    return out


def _merge(chs, plan, a: int, b: int, transition: str, seed, first: int = 0) -> Channel:
    """Channel of the snapshots ``a`` to ``b`` from overlapping segments.

    Paths of neighbouring segments are independent and are cross-faded in power
    (amplitude sqrt(w)). The LOS path is the same deterministic path in two LOS
    segments, so there it is cross-faded in amplitude (w) to keep its power flat.
    Column 0 holds the direct path (if any segment has one), so it stays one path
    through the cross-fades. The other paths use two banks of columns: even segments
    bank A, odd segments bank B. ``first`` is the number of the first segment."""
    if transition not in ("crossfade", "paired"):
        raise ValueError("transition must be 'crossfade' or 'paired'")
    K = len(chs)
    los = [_has_direct(c) for c in chs]
    L = 1 if any(los) else 0
    f_in = [np.ones(p["idx"].size) if p["u_in"] is None or k == 0
            else np.sin(0.5 * np.pi * p["u_in"]) ** 2 for k, p in enumerate(plan)]
    f_out = [np.ones(p["idx"].size) if p["u_out"] is None
             else np.cos(0.5 * np.pi * p["u_out"]) ** 2 for p in plan]
    n_nlos = [c.n_paths - (1 if h else 0) for c, h in zip(chs, los)]
    w_path = [np.repeat((fi * fo)[:, None], n, axis=1) for fi, fo, n in zip(f_in, f_out, n_nlos)]
    if transition == "paired":
        w_path = [np.ones((p["idx"].size, n)) for p, n in zip(plan, n_nlos)]
        for k in range(K - 1):
            both = np.intersect1d(plan[k]["idx"], plan[k + 1]["idx"])
            if both.size == 0:
                continue
            i_o = np.searchsorted(plan[k]["idx"], both)
            i_n = np.searchsorted(plan[k + 1]["idx"], both)
            pw = [np.mean(np.sum(np.abs(c.coeff[i][..., 1 if h else 0:]) ** 2, axis=(1, 2)), axis=0)
                  for c, i, h in ((chs[k], i_o, los[k]), (chs[k + 1], i_n, los[k + 1]))]
            r_o, r_n = _pair_ramps(pw[0], pw[1], plan[k]["u_out"][i_o], list(seed) + [first + k])
            w_path[k][i_o] *= np.cos(0.5 * np.pi * r_o) ** 2
            w_path[k + 1][i_n] *= np.sin(0.5 * np.pi * r_n) ** 2
    bank = [(first + k) % 2 for k in range(K)]
    nA = max([n for n, q in zip(n_nlos, bank) if q == 0] or [0])
    nB = max([n for n, q in zip(n_nlos, bank) if q == 1] or [0])
    T = b - a
    U, S = chs[0].coeff.shape[1:3]
    P = L + nA + nB
    coeff = np.zeros((T, U, S, P), dtype=complex)
    delays = np.zeros((T, P))
    known = np.zeros((T, P), dtype=bool)
    elem = np.zeros((T, U, S, P)) if chs[0].element_delays is not None else None
    lin = np.zeros(T)
    segments = []
    for k, c in enumerate(chs):
        idx = plan[k]["idx"]
        use = np.flatnonzero((idx >= a) & (idx < b))
        if use.size == 0:
            continue
        t = idx[use] - a
        w = (f_in[k] * f_out[k])[use]
        fst = 1 if los[k] else 0
        if los[k]:
            a_in = f_in[k] if k > 0 and los[k - 1] else np.sqrt(f_in[k])
            a_out = f_out[k] if k + 1 < K and los[k + 1] else np.sqrt(f_out[k])
            coeff[t, :, :, 0] += (a_in * a_out)[use][:, None, None] * c.coeff[use][..., 0]
            on = w > 0
            delays[t[on], 0], known[t[on], 0] = c.delays[use[on], 0], True
            if elem is not None:
                elem[t[on], :, :, 0] = c.element_delays[use[on]][..., 0]
        off = L + (0 if bank[k] == 0 else nA)
        sl = slice(off, off + n_nlos[k])
        wp = w_path[k][use]
        coeff[t, :, :, sl] += np.sqrt(wp)[:, None, None] * c.coeff[use][..., fst:]
        # segments that share a bank do not overlap; a snapshot where both have weight 0
        # keeps the later one
        free = (w > 0) | ~known[t, off:off + 1].any(axis=1) if n_nlos[k] else np.zeros(t.size, bool)
        delays[t[free], sl] = c.delays[use[free], fst:]
        known[t[free], sl] = True
        if elem is not None:
            elem[t[free], :, :, sl] = c.element_delays[use[free]][..., fst:]
        lin[t] += w * 10 ** (-np.broadcast_to(np.asarray(c.loss_db, dtype=float),
                                              idx.shape)[use] / 10)
        src = (c.segments or [{}])[0]
        segments.append(dict(start=int(idx[use[0]]), stop=int(idx[use[-1]]) + 1, state=c.state,
                             lsp=c.lsp, weight=w, scenario=src.get("scenario", c.name)))
    everywhere = np.arange(T)
    for p in range(P):   # unused snapshots of a column hold the next delay in use (or the last)
        good = np.flatnonzero(known[:, p])
        if 0 < good.size < T:
            src = good[np.minimum(np.searchsorted(good, everywhere), good.size - 1)]
            delays[:, p] = delays[src, p]
            if elem is not None:
                elem[..., p] = elem[src, ..., p]
    ref = chs[-1] if first > 0 or K == 1 else chs[0]
    out = Channel(coeff=coeff, delays=delays, fc=ref.fc, times=np.arange(T, dtype=float),
                  rx_positions=np.zeros((T, 3)), tx_position=ref.tx_position, state=ref.state,
                  los=ref.los, loss_db=-10 * np.log10(lin + 1e-300), lsp=ref.lsp,
                  path_info=ref.path_info, clusters=ref.clusters, element_delays=elem)
    out.segments = segments
    return out


def _los_angles(dvec) -> dict:
    """Angles [deg] of the direct path; ``dvec`` points from the receiver to the transmitter."""
    tz, tp = angles_of(-dvec)  # departure (tx -> rx)
    rz, rp = angles_of(dvec)   # arrival (rx -> tx)
    return dict(aod=np.rad2deg(tp), zod=np.rad2deg(tz), aoa=np.rad2deg(rp), zoa=np.rad2deg(rz))


def _ricean_split(k_lin):
    """Power fractions (LOS, NLOS) for a linear K-factor (K = inf: LOS only)."""
    if np.isinf(k_lin):
        return 1.0, 0.0
    return k_lin / (k_lin + 1.0), 1.0 / (k_lin + 1.0)


def _progress(done, total, width=40):
    import sys
    n = int(width * done / max(total, 1))
    sys.stderr.write(f"\r[{'#' * n}{'.' * (width - n)}] {done}/{total}")
    if done >= total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def _circ_mean(deg):
    a = np.deg2rad(deg)
    return float(np.rad2deg(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))
