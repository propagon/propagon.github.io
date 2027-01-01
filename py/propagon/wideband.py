"""Ray tracing over a whole band (7.6).

:meth:`RayTracer.trace <propagon.raytrace.RayTracer.trace>` gives every path one
amplitude, that of the carrier. Over a wide band this is not enough: a wall of
plaster reflects 8 GHz and hides from 10 GHz, edges bend low frequencies
further, oxygen takes 60 GHz and leaves 70 GHz, and antennas change their
patterns. :meth:`RayTracer.trace_band <propagon.raytrace.RayTracer.trace_band>`
searches the paths once and works out their amplitudes at as many frequencies
as they need. The result, :class:`BandPaths`, is a
:class:`~propagon.raytrace.Paths` at the middle of the band that also knows the
amplitudes everywhere else in it::

    paths = tracer.trace_band(tx, rx, (57e9, 64e9))
    paths.response(np.linspace(57e9, 64e9, 1001))      # (receivers, frequencies, rx ports, tx ports)
    t, h = paths.impulse_response()                    # what a receiver with this bandwidth sees
    channel = paths.to_channel(taps=7)[0]              # for every other part of Propagon

The frequencies are Chebyshev points of the band. Their number is doubled
until the amplitudes in between are known within ``tol``.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .geometry import SPEED_OF_LIGHT
from .raytrace import Paths

__all__ = ["BandPaths", "BandAntenna", "trace_band", "chebyshev", "interpolation"]

KIND_GRATING = 8


# --------------------------------------------------------------------------- #
# Interpolation between frequencies
# --------------------------------------------------------------------------- #
def chebyshev(lo: float, hi: float, n: int) -> np.ndarray:
    """``n`` Chebyshev points from ``lo`` to ``hi``, both ends included. The points for ``2 n - 1`` contain those for ``n``."""
    if n == 1:
        return np.array([0.5 * (lo + hi)])
    x = np.cos(np.pi * np.arange(n) / (n - 1))
    return 0.5 * (lo + hi) - 0.5 * (hi - lo) * x


def interpolation(nodes, f) -> np.ndarray:
    """Matrix ``(F, K)`` that takes values at the points of :func:`chebyshev` to the
    frequencies ``f``: the polynomial through all of them (barycentric formula)."""
    x, f = np.asarray(nodes, float), np.atleast_1d(np.asarray(f, float))
    if len(x) == 1:
        return np.ones((len(f), 1))
    w = (-1.0) ** np.arange(len(x))
    w[[0, -1]] *= 0.5
    d = f[:, None] - x[None]
    hit = np.abs(d) <= 1e-12 * np.abs(x).max()
    q = w / np.where(hit, 1.0, d)
    M = q / q.sum(1, keepdims=True)
    on = hit.any(1)
    M[on] = hit[on]
    return M


def _between(x, f) -> np.ndarray:
    """Matrix ``(F, K)`` of a piecewise cubic through values at any increasing points ``x``; constant outside."""
    x, f = np.asarray(x, float), np.clip(np.atleast_1d(np.asarray(f, float)), np.min(x), np.max(x))
    m = min(4, len(x))
    first = np.clip(np.searchsorted(x, f, side="right") - 1 - (m - 1) // 2, 0, len(x) - m)
    M = np.zeros((len(f), len(x)))
    for i in range(m):
        c = np.ones(len(f))
        for j in range(m):
            if j != i:
                c = c * (f - x[first + j]) / (x[first + i] - x[first + j])
        M[np.arange(len(f)), first + i] = c
    return M


# --------------------------------------------------------------------------- #
# Antennas
# --------------------------------------------------------------------------- #
class BandAntenna:
    """An antenna with a pattern of its own at every frequency.

    ``arrays``: the same antenna (:class:`~propagon.arrayant.PatternArray`, each
    with its ``fc``) at several frequencies. In between, the complex fields are interpolated by
    cubic polynomials. :meth:`over` finds out by itself how many frequencies it takes. Every
    simulator of Propagon gets the pattern at its own carrier (:meth:`with_fc`)."""

    def __init__(self, arrays):
        arrays = sorted(arrays, key=lambda a: a.fc or 0)
        self.freqs = np.array([a.fc or 0 for a in arrays], float)
        if not len(arrays) or np.any(self.freqs <= 0) or np.any(np.diff(self.freqs) <= 0):
            raise ValueError("give antennas at different frequencies, each with its fc")
        self.arrays = arrays

    @classmethod
    def over(cls, band, pattern, tol: float = 0.02, most: int = 129) -> "BandAntenna":
        """The antenna over ``band = (lowest, highest)`` (Hz) from a function that gives it at one frequency.

        Example: ``BandAntenna.over((2e9, 11e9), lambda f: model.solve(f).pattern_array())`` with a
        model of :mod:`propagon.fullwave`. It starts with five frequencies and adds more
        wherever the fields in between are off by more than ``tol`` of the strongest field, up to ``most``."""
        known = {f: pattern(f) for f in np.linspace(*map(float, band), 5)}
        gaps = list(zip(sorted(known)[:-1], sorted(known)[1:]))
        while gaps and len(known) < most:
            now, wide = cls(known.values()), []
            new = {0.5 * (a + b): pattern(0.5 * (a + b)) for a, b in gaps}
            top = max(np.max(np.abs(x.e_theta) ** 2 + np.abs(x.e_phi) ** 2) for x in (*known.values(), *new.values()))
            for (a, b), (f, x) in zip(gaps, new.items()):
                y = now.with_fc(f)
                if np.max(np.abs(x.e_theta - y.e_theta) ** 2 + np.abs(x.e_phi - y.e_phi) ** 2) > tol ** 2 * top:
                    wide += [(a, f), (f, b)]
            known.update(new)
            gaps = wide
        return cls(known.values())

    @property
    def n_elements(self) -> int:
        return self.arrays[0].n_elements

    def with_fc(self, fc: float):
        """The antenna at one frequency, a :class:`~propagon.arrayant.PatternArray`."""
        a = self.arrays[int(np.argmin(np.abs(self.freqs - fc)))]
        w = _between(self.freqs, fc)[0]
        return dataclasses.replace(a, e_theta=sum(c * b.e_theta for c, b in zip(w, self.arrays)), fc=float(fc),
                                   e_phi=sum(c * b.e_phi for c, b in zip(w, self.arrays)))

    def fields(self, directions, orientation, freqs):
        """``(F_theta, F_phi)``, each ``(F, P, elements)``, for the ``P`` directions at ``freqs``."""
        w = _between(self.freqs, freqs)
        use = np.nonzero(np.any(w != 0, 0))[0]
        f = [self.arrays[k].field_gcs(directions, orientation) for k in use]
        return tuple(np.einsum("fk,kpe->fpe", w[:, use], np.stack([x[i] for x in f])) for i in range(2))


def _antenna(array, fc):
    """The antenna at rest (positions and port weights in metres of the design frequency) and its fields over frequency."""
    from .antenna import AntennaArray
    array = array or AntennaArray.omni()
    if isinstance(array, BandAntenna):
        return array.with_fc(fc), array.fields
    still = array if array.fc else array.with_fc(fc)
    return still, lambda d, o, f: tuple(x[None] for x in still.field_gcs(d, o))


# --------------------------------------------------------------------------- #
# Paths over a band
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class BandPaths(Paths):
    """Paths whose amplitudes are known over a band.

    Everything of :class:`~propagon.raytrace.Paths` holds at ``fc``, the middle of the
    band.

    nodes : ``(K,)`` the traced frequencies (Hz).
    a_nodes : ``(K, N, P, 2, 2)`` the amplitudes ``a`` there.
    late : ``(N, P)`` how much later than ``delay`` the energy of a path arrives (s): waves are
        slower inside a wall, and echoes inside it take longer.
    error : largest error of the amplitudes between the nodes when only every other node is
        used, as a share of the field at a receiver (with all of them it is far smaller)."""

    nodes: np.ndarray | None = None
    a_nodes: np.ndarray | None = None
    late: np.ndarray | None = None
    error: float = 0.0

    @property
    def band(self):
        """Lowest and highest frequency (Hz)."""
        return float(self.nodes[0]), float(self.nodes[-1])

    @property
    def arrival(self) -> np.ndarray:
        """When the energy of each path arrives (s), ``(N, P)``: ``delay + late``."""
        return self.delay + self.late

    @property
    def _echoes(self):
        """The longest echo (s) inside a wall that the nodes can follow: half a turn between two of them."""
        lo, hi = self.band
        return len(self.nodes) / (np.pi * (hi - lo)) if hi > lo else 0.0

    def _slow(self, freqs, i=slice(None), v=slice(None)):
        """The frequencies as an array and the amplitudes there without the turn ``exp(-j 2 pi (f - fc) late)``."""
        f = np.atleast_1d(np.asarray(freqs, float))
        lo, hi = self.band
        if f.size and (f.min() < lo - 1e-9 * hi or f.max() > hi + 1e-9 * hi):
            raise ValueError(f"the paths were traced from {lo / 1e9:g} to {hi / 1e9:g} GHz")
        turn = np.exp(2j * np.pi * np.multiply.outer(self.nodes - self.fc, self.late[i][..., v]))
        # the free-space factor 1 / f is also taken out of what is interpolated
        return f, np.einsum("fk,k...->f...", interpolation(self.nodes, f) * self.nodes[None] / f[:, None],
                            self.a_nodes[:, i][..., v, :, :] * turn[..., None, None])

    def a_at(self, freqs) -> np.ndarray:
        """Field transfer ``(F, N, P, 2, 2)`` of every path at ``freqs`` (as ``a``)."""
        f, a = self._slow(freqs)
        return a * np.exp(-2j * np.pi * np.multiply.outer(f - self.fc, self.late))[..., None, None]

    def at(self, f: float) -> Paths:
        """The paths at one frequency of the band, as :meth:`RayTracer.trace` gives them."""
        own = {x.name: getattr(self, x.name) for x in dataclasses.fields(Paths)}
        s = float(f) / self.fc
        return Paths(**{**own, "fc": float(f), "a": self.a_at(f)[0], "doppler": None if self.doppler is None else self.doppler * s,
                        "sway": None if self.sway is None else self.sway * s})

    def power(self, freqs, tx_pol: str = "V") -> np.ndarray:
        """Sum of the path powers ``(N, F)`` for isotropic antennas."""
        j = 0 if tx_pol.upper() == "V" else 1
        a = self.a_at(freqs)[..., j]
        return np.sum(np.where(self.valid[None], np.sum(np.abs(a) ** 2, -1), 0), -1).T

    # ------------------------------------------------------------------ #
    def _path_response(self, i, freqs, tx_array, rx_array, tx_orientation, rx_orientation):
        """Field transfer ``(F, U, S, P)`` of every path of receiver ``i`` between the ports, without the turns
        ``exp(-j 2 pi f delay)`` and ``exp(-j 2 pi (f - fc) late)``."""
        v = self.valid[i]
        f, A = self._slow(freqs, i, v)
        k = 2 * np.pi * f / SPEED_OF_LIGHT
        ends = []
        for array, o, d in zip((tx_array, rx_array), self._turns(i, tx_orientation, rx_orientation), (self.dod[i, v], self.doa[i, v])):
            still, fields = _antenna(array, self.fc)
            turn = np.exp(1j * k[:, None, None] * (d @ still.positions_gcs(o).T)[None])      # (F, P, elements)
            F = np.stack([x * turn for x in fields(d, o, f)], 2)                             # (F, P, 2, elements)
            W = still.port_weights()
            ends.append(F if W is None else F @ W)
        return np.einsum("fpau,fpab,fpbs->fusp", ends[1], A, ends[0], optimize=True)

    def response(self, freqs, tx_array=None, rx_array=None, tx_orientation=None, rx_orientation=None,
                 rx_index=None, excess_delay: bool = False) -> np.ndarray:
        """Frequency response ``(N, F, n_rx, n_tx)`` at ``freqs`` (Hz, inside the band).

        Amplitudes, antenna patterns (:class:`BandAntenna`) and the phases across
        the arrays all follow the frequency: elements keep their places in
        metres, those of the design frequency ``fc`` of the array or of the middle of the band.
        ``excess_delay`` takes away the delay of the first path."""
        f = np.atleast_1d(np.asarray(freqs, float))
        idx = range(self.n_rx) if rx_index is None else np.atleast_1d(rx_index)
        out = []
        for i in idx:
            tau, late = self.delay[i, self.valid[i]], self.late[i, self.valid[i]]
            if excess_delay and len(tau):
                tau = tau - tau.min()
            parts, step = [], max(1, int(4e6 // max(len(tau) * 64, 1)))
            for s in range(0, len(f), step):
                g = f[s:s + step]
                H = self._path_response(i, g, tx_array, rx_array, tx_orientation, rx_orientation)
                parts.append(np.einsum("fusp,fp->fus", H, np.exp(-2j * np.pi * np.mod(np.outer(g, tau) + np.outer(g - self.fc, late), 1.0))))
            out.append(np.concatenate(parts))
        return np.stack(out)

    def impulse_response(self, tx_array=None, rx_array=None, tx_orientation=None, rx_orientation=None,
                         rx_index=None, window: str = "hann", oversample: int = 4):
        """What receivers with the whole band see over time.

        Returns the delays ``t (M,)`` in seconds and the complex response
        ``h (N, M, n_rx, n_tx)`` around ``fc``. A single path that does not change with
        frequency gives a peak of the height of its amplitude. ``window``: ``"hann"``,
        ``"blackman"`` or ``"none"`` over the band; ``oversample``: samples per ``1 / bandwidth``."""
        lo, hi = self.band
        B = hi - lo
        idx = np.arange(self.n_rx) if rx_index is None else np.atleast_1d(rx_index)
        on = self.valid[idx]
        if B <= 0 or not on.any():
            raise ValueError("an impulse response needs a band and at least one path")
        start = self.delay[idx][on].min() - 4 / B
        n = int(np.ceil(1.1 * (self.arrival[idx][on].max() - start + self._echoes) * B)) + 24
        f = lo + (np.arange(n) + 0.5) * B / n
        x = (np.arange(n) + 0.5) / n
        w = {"hann": 0.5 - 0.5 * np.cos(2 * np.pi * x), "blackman": 0.42 - 0.5 * np.cos(2 * np.pi * x) + 0.08 * np.cos(4 * np.pi * x),
             "none": np.ones(n)}[window]
        H = self.response(f, tx_array, rx_array, tx_orientation, rx_orientation, rx_index=idx)
        m = n * int(oversample)
        t = start + np.arange(m) / (B * oversample)
        H = H * (w / w.sum() * np.exp(2j * np.pi * np.mod(f * start, 1.0)))[None, :, None, None]
        h = np.fft.ifft(H, m, axis=1) * m                                    # sum over f of H exp(j 2 pi n (t - start) B / n)
        return t, h * np.exp(2j * np.pi * np.mod((f[0] - self.fc) * (t - start), 1.0) - 2j * np.pi * np.mod(self.fc * start, 1.0))[None, :, None, None]

    def receive(self, signal, sample_rate: float, tx_array=None, rx_array=None, tx_orientation=None,
                rx_orientation=None, rx_index=None):
        """The received waveforms for the transmitted ``signal (n,)`` or ``(n, n_tx)``, complex samples around ``fc``.

        Returns the times ``t (M,)`` after the first sent sample and the samples ``y (N, M, n_rx)``. What the
        signal has outside the band is cut off."""
        x = np.asarray(signal, complex)
        x = x[:, None] if x.ndim == 1 else x
        idx = np.arange(self.n_rx) if rx_index is None else np.atleast_1d(rx_index)
        on = self.valid[idx]
        first, last = (self.delay[idx][on].min(), self.arrival[idx][on].max() + self._echoes) if on.any() else (0.0, 0.0)
        start = np.floor(first * sample_rate - 8) / sample_rate
        n = len(x) + int(np.ceil((last - start) * sample_rate)) + 16
        fb = np.fft.fftfreq(n, 1 / sample_rate)
        lo, hi = self.band
        on = (self.fc + fb >= lo) & (self.fc + fb <= hi)
        H = self.response(self.fc + fb[on], tx_array, rx_array, tx_orientation, rx_orientation, rx_index=idx)
        X = np.fft.fft(x, n, axis=0)[on]
        Y = np.zeros((len(idx), n, H.shape[2]), complex)
        Y[:, on] = np.einsum("nfus,fs->nfu", H, np.broadcast_to(X, (len(X), H.shape[3]))) * np.exp(2j * np.pi * np.mod(fb[on] * start, 1.0))[None, :, None]
        return start + np.arange(n) / sample_rate, np.fft.ifft(Y, axis=1)

    def to_channel(self, tx_array=None, rx_array=None, tx_orientation=None, rx_orientation=None,
                   rx_index=None, times=None, taps: int | None = 1, bandwidth: float | None = None, tol: float = 0.03) -> list:
        """One :class:`~propagon.Channel` per receiver, as :meth:`Paths.to_channel <propagon.raytrace.Paths.to_channel>`.

        The delays are those of the energy (``delay + late``). With ``taps`` larger than one each path becomes that
        many copies close to each other in time that together have its frequency response over ``bandwidth`` (default: the whole band):
        the changes of its amplitude, of the antenna patterns and of the phases across the arrays. The
        channel then works in every part of Propagon. ``taps=None`` takes as many as an error of ``tol`` needs, at most 65.
        ``path_info["fit_error"]`` is the largest difference from :meth:`response` in the band, as a share of the mean field."""
        kw = dict(tx_array=tx_array, rx_array=rx_array, tx_orientation=tx_orientation, rx_orientation=rx_orientation)
        out = super().to_channel(rx_index=rx_index, times=times)
        lo, hi = self.band
        B = float(bandwidth or hi - lo)
        if B > (hi - lo) * (1 + 1e-9):
            raise ValueError(f"the paths were traced over {(hi - lo) / 1e6:g} MHz only")
        idx = range(self.n_rx) if rx_index is None else np.atleast_1d(rx_index)
        x = np.sin(0.5 * np.pi * np.linspace(-1, 1, 161)) * 0.5 * B          # the ends of the band count more: fewer ripples
        gap = 1 / (1.25 * B) if B > 0 else 0.0
        for ch, i in zip(out, idx):
            v = self.valid[i]
            carrier = np.exp(-2j * np.pi * np.mod(self.fc * self.delay[i, v], 1.0))
            c = (self._path_response(i, self.fc, **kw)[0] * carrier)[..., None]                          # (U, S, P, copies)
            shift, n, error = np.zeros((v.sum(), 1)), 1, 0.0
            if v.any() and hi > lo:
                want = self._path_response(i, np.clip(self.fc + x, lo, hi), **kw) * carrier
                size = np.sqrt(np.mean(np.sum(np.abs(want) ** 2, -1))) + 1e-300
                error = float(np.sqrt(np.max(np.sum(np.abs(want - c[..., 0]) ** 2, -1))) / size)
                for n in ([int(taps)] if taps else [1, 3, 5, 9, 17, 33, 65]):
                    if n == 1 and (taps == 1 or error <= tol):
                        break
                    W = np.exp(-2j * np.pi * gap * np.outer(x, np.arange(n) - (n - 1) / 2))
                    solve, best = np.linalg.pinv(W, rcond=1e-5), np.full(v.sum(), np.inf)
                    c, shift = np.empty(want.shape[1:] + (n,), complex), np.empty((v.sum(), n))
                    for off in n * np.array([0, 0.125, 0.25, 0.375]):        # echoes come after most of the energy: later copies may suit better
                        turned = want * np.exp(2j * np.pi * gap * off * x)[:, None, None, None]
                        d = np.einsum("qf,fusp->uspq", solve, turned)
                        miss = np.sum(np.abs(np.einsum("uspq,fq->fusp", d, W) - turned) ** 2, (0, 1, 2))
                        on = miss < best
                        best[on], c[:, :, on], shift[on] = miss[on], d[:, :, on], gap * (off + np.arange(n) - (n - 1) / 2)
                    left = np.einsum("uspq,fpq->fusp", c, np.exp(-2j * np.pi * np.multiply.outer(x, shift))) - want
                    error = float(np.sqrt(np.max(np.sum(np.abs(left) ** 2, -1))) / size)
                    if error <= tol:
                        break
            turn = np.exp(2j * np.pi * np.outer(ch.times, ch.path_info["doppler"]))[:, None, None, :, None] if times is not None else 1.0
            ch.coeff = np.broadcast_to(c[None] * turn, (len(ch.times),) + c.shape).reshape((len(ch.times),) + c.shape[:2] + (-1,)).copy()
            ch.delays = ((ch.delays + self.late[i, v])[:, :, None] + shift).reshape(len(ch.times), -1)
            ch.path_info.update(fit_error=error, taps=n)
        return out


# --------------------------------------------------------------------------- #
# Tracing
# --------------------------------------------------------------------------- #
class _Memo:
    """Answers of the geometry queries of a trace: the next frequency asks the same questions."""

    OF_THE_TRANSMITTER = ("launch", "edges")                 # answers that do not depend on the receivers

    def __init__(self):
        self.known = {}

    def next_receivers(self):
        """Forget what only the last group of receivers needed."""
        self.known = {k: v for k, v in self.known.items() if k[0] in self.OF_THE_TRANSMITTER}

    def __call__(self, name, ask, *args):
        key = (name,) + tuple((a.shape, a.tobytes()) if isinstance(a, np.ndarray) else a for a in args)
        key = (name, hash(key), len(key))
        if key not in self.known:
            self.known[key] = ask(*args)
        got = self.known[key]
        return tuple(x.copy() for x in got) if isinstance(got, tuple) else [x.copy() for x in got] if isinstance(got, list) else got.copy()


def _grating_orders(rt, p, i, j):
    """Which extra direction of its wall each path of kind 8 takes: ``(n, 2)`` whole numbers."""
    lam, out = SPEED_OF_LIGHT / p.fc, np.zeros((len(i), 2), int)
    for q, (a, b) in enumerate(zip(i, j)):
        f = p.faces[a, b, 0]
        surf, n = rt.scene.materials[rt.faces.material[f]].surface, rt.faces.normal[f]
        F = surf.frame((n * np.sign(p.tx @ n - rt.faces.offset[f]))[None], rt._longest_sides(np.array([f])))[0]
        bend = F[:2] @ (p.doa[a, b] - p.dod[a, b])                           # the two directions and the grating add to nothing
        P = p.points[a, b, 0]
        t1, t2 = (P - p.tx) / np.linalg.norm(P - p.tx), (P - p.rx[a]) / np.linalg.norm(P - p.rx[a])
        bend = -F[:2] @ (t1 + t2)
        for axis, period in enumerate(surf.cell.period):
            if period is not None:
                out[q, axis] = int(np.round(bend[axis] * period / lam))
    return out


def _rows(rt, p, D, T):
    """What makes a path the same path at another frequency, one row of whole numbers per path."""
    i, j = np.nonzero(p.valid)
    n = len(i)

    def wide(x, shape, fill):
        out = np.full((n,) + shape, fill, dtype=np.int64)
        out[tuple(slice(0, s) for s in x.shape)] = x
        return out.reshape(n, -1)
    pts = p.points[i, j]
    pts = np.where(np.isfinite(pts), np.round(np.nan_to_num(pts) * 1e4), -9e15).astype(np.int64)
    moving = p.kind[i, j] == KIND_GRATING
    if moving.any():
        pts[moving] = 0
        pts[moving, 0, :2] = _grating_orders(rt, p, i[moving], j[moving])
    rows = np.concatenate([np.c_[i, p.kind[i, j], p.order[i, j]], wide(p.faces[i, j], (D,), -1), wide(p.interactions[i, j], (D,), 0),
                           wide(p.tiles[i, j] if p.tiles is not None else np.zeros((n, 0)), (D,), -1),
                           wide(p.crossings[i, j] if p.crossings is not None else np.zeros((n, 0, 0)), (D + 1, T), -1),
                           wide(pts, (D, 3), int(-9e15))], 1)
    return i, j, rows


def _same(p, q):
    """The same paths in the same places."""
    if p is q:
        return True
    if p.valid.shape != q.valid.shape or not np.array_equal(p.valid, q.valid) or np.any(p.kind == KIND_GRATING):
        return False
    for key in ("kind", "order", "faces", "interactions", "transmissions", "tiles", "crossings"):
        a, b = getattr(p, key), getattr(q, key)
        if (a is None) != (b is None) or a is not None and not np.array_equal(a, b):
            return False
    return np.allclose(p.delay, q.delay, rtol=0, atol=1e-15) and p.points.shape == q.points.shape and np.allclose(
        p.points, q.points, rtol=0, atol=1e-6, equal_nan=True)


def _join(rt, traces, close, fc):
    """One :class:`BandPaths` from the paths at every node: the same paths side by side, with a zero where one is missing.
    ``close``: traces a little apart from some of the nodes, which tell when the energy arrives."""
    nodes, extra = np.array([p.fc for p in traces]), np.array([p.fc for p in close])
    traces = list(traces) + list(close)
    near = np.argsort(np.abs([p.fc - fc for p in traces]), kind="stable")
    mid = traces[near[0]]
    if all(_same(p, mid) for p in traces):
        own = {x.name: getattr(mid, x.name) for x in dataclasses.fields(Paths)}
        return _finish(own, nodes, extra, np.stack([p.a for p in traces]), fc)
    D = max(p.points.shape[2] for p in traces)
    T = max(p.crossings.shape[3] if p.crossings is not None else 0 for p in traces)
    parts = [_rows(rt, p, D, T) for p in traces]
    start = np.cumsum([0] + [len(r[0]) for r in parts])
    _, name = np.unique(np.concatenate([r[2] for r in parts]), axis=0, return_inverse=True)
    name = name.reshape(-1)
    # equal rows at one frequency keep their order
    twice = np.empty(len(name), int)
    for k in range(len(parts)):
        x = name[start[k]:start[k + 1]]
        o = np.argsort(x, kind="stable")
        twice[start[k] + o] = np.arange(len(x)) - np.searchsorted(x[o], x[o])
    _, code = np.unique(name + len(name) * twice, return_inverse=True)
    codes = [code[start[k]:start[k + 1]] for k in range(len(parts))]
    n = int(code.max()) + 1
    home, place = np.full(n, -1), np.zeros((n, 2), int)                      # the trace nearest to fc that has the path
    for k in near:
        new = home[codes[k]] < 0
        home[codes[k][new]] = k
        place[codes[k][new]] = np.c_[parts[k][0], parts[k][1]][new]

    def pick(key, fill):
        shape = np.max([getattr(p, key).shape[2:] for p in traces], axis=0).astype(int)
        out = np.full((n,) + tuple(shape), fill, getattr(mid, key).dtype)
        for k in np.unique(home):
            on = np.nonzero(home == k)[0]
            x = getattr(traces[k], key)[place[on, 0], place[on, 1]]
            part = np.full((len(on),) + tuple(shape), fill, out.dtype)
            part[(slice(None),) + tuple(slice(0, m) for m in x.shape[1:])] = x
            out[on] = part
        return out
    fills = dict(delay=0.0, dod=0.0, doa=0.0, kind=-1, order=0, points=np.nan, faces=-1, interactions=0, transmissions=0, tiles=-1, crossings=-1,
                 scatter_phase=1.0, sway=0.0)
    own = {key: pick(key, fill) for key, fill in fills.items() if all(getattr(p, key) is not None for p in traces)}
    # one row per receiver, sorted by delay
    rx, delay = place[:, 0], own["delay"]
    order = np.lexsort((delay, rx))
    N = len(mid.rx)
    count = np.bincount(rx, minlength=N)
    slot = np.empty(n, int)
    slot[order] = np.arange(n) - np.r_[0, np.cumsum(count)[:-1]][rx[order]]

    def pad(x, fill):
        out = np.full((N, int(count.max())) + x.shape[1:], fill, x.dtype)
        out[rx, slot] = x
        return out
    A = np.zeros((len(traces), N, int(count.max()), 2, 2), complex)
    for k, p in enumerate(traces):
        i, j, _ = parts[k]
        moved = p.delay[i, j] - delay[codes[k]]                              # only the extra directions of walls move with frequency
        A[k, rx[codes[k]], slot[codes[k]]] = p.a[i, j] * np.exp(-2j * np.pi * p.fc * moved)[:, None, None]
    own = {key: pad(x, fills[key]) for key, x in own.items()}
    return _finish(dict(own, tx=mid.tx, rx=mid.rx, valid=pad(np.ones(n, bool), False), info=dict(mid.info)), nodes, extra, A, fc)


def _finish(own, nodes, extra, A, fc):
    """The result from the common fields, the amplitudes ``A`` at the nodes and at the frequencies ``extra`` next to some of them."""
    m, late = len(nodes), np.zeros(A.shape[1:3])
    if len(extra):
        k = np.argmin(np.abs(extra[:, None] - nodes), 1)
        x, y = A[k] * nodes[k][:, None, None, None, None], A[m:] * extra[:, None, None, None, None]
        speed = np.angle(np.sum(np.conj(x) * y, (-1, -2))) / (2 * np.pi * (extra - nodes[k]))[:, None, None]
        w = np.sum(np.abs(x) ** 2, (-1, -2))                                 # the mean over the band, weighted with the power
        late = -np.sum(w * speed, 0) / np.maximum(w.sum(0), 1e-300)
    out = BandPaths(**{**own, "fc": float(fc), "a": A[0]}, nodes=nodes, a_nodes=A[:m], late=late)
    out.a = out.a_at(fc)[0]
    return out


def trace_band(tracer, tx, rx, band, tol: float = 0.01, nodes: int | None = None, max_nodes: int = 257, tx_velocity=None,
               rx_velocity=None) -> BandPaths:
    """See :meth:`RayTracer.trace_band <propagon.raytrace.RayTracer.trace_band>`."""
    lo, hi = (float(x) for x in band)
    if not 0 < lo <= hi:
        raise ValueError("band is (lowest, highest) in Hz")
    fc = 0.5 * (lo + hi)
    tracer.update()
    tracer._memo, tracer._band = _Memo(), None if lo == hi else (lo, hi)
    ask = lambda freqs: [tracer._trace_one(tx, rx, f) for f in freqs]     # noqa: E731
    try:
        n = 1 if lo == hi else (max(2, int(nodes)) if nodes else 5)
        f = chebyshev(lo, hi, n)
        traces, close, error = ask(f), [], 0.0
        if n > 1:
            # the change of the phase over a small step tells when the energy of each path arrives
            few = np.unique(np.linspace(0, n - 1, min(n, 5)).astype(int))
            step = np.where(f[few] < fc, 1, -1) * min(1e-3 * (hi - lo), 1e-5 * fc)
            close = ask(f[few] + step)
        out = _join(tracer, traces, close, fc)
        while not nodes and n > 1:
            m = 2 * n - 1
            f = chebyshev(lo, hi, m)
            both = [None] * m
            both[::2], both[1::2] = traces, ask(f[1::2])
            new = _join(tracer, both, close, fc)
            # what the old nodes say about the new ones, against what was traced there
            half = dataclasses.replace(new, nodes=new.nodes[::2], a_nodes=new.a_nodes[::2])
            miss = np.sum(np.abs(half.a_at(new.nodes[1::2]) - new.a_nodes[1::2]) ** 2, (2, 3, 4))
            size = np.mean(np.sum(np.abs(new.a_nodes) ** 2, (2, 3, 4)), 0)
            error = float(np.sqrt(np.max(miss / np.maximum(size, 1e-300)[None], initial=0.0)))
            traces, out, n = both, new, m
            if error <= tol:
                break
            if 2 * n - 1 > max_nodes:
                import warnings
                warnings.warn(f"the paths change so fast with frequency that {n} frequencies may leave an error of up to {100 * error:.1f} %; "
                              "split the band or raise max_nodes", stacklevel=3)
                break
        out.error = error
    finally:
        tracer._memo = tracer._band = None
    return tracer._with_doppler(out, tx_velocity, rx_velocity, tx, rx)
