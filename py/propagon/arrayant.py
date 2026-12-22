"""Pattern-based antenna arrays (antenna toolbox).

A :class:`PatternArray` stores the complex far-field patterns ``F_theta`` and
``F_phi`` of every element on an elevation x azimuth grid, the element
positions in metres and a coupling matrix that maps elements to ports. It can
be used anywhere an :class:`~propagon.antenna.AntennaArray` is accepted
(``Transmitter(array=...)``, ``Receiver(array=...)``).

Angles follow the geographic convention used by most measurement files:
azimuth ``phi`` in (-180, 180] deg counter-clockwise from the local +x axis
(the boresight) and elevation in [-90, 90] deg from the horizon (90 = up).
Field components are in the spherical basis (theta-hat, phi-hat) of the local
antenna coordinates, with theta the zenith angle (TR 38.901 Sec. 7.1).

Generators (see :func:`generate`) are written from the published definitions:
TR 38.901 Sec. 7.3 (element, single- and multi-panel arrays), TR 36.873
Sec. 7.1 (3-D arrays with K = 1 or K = M), TR 36.814 Table A.2.1.1-2 (macro
sector antenna), TR 38.811 Sec. 6.4.1 (circular aperture), textbook dipole
patterns, and a parametric beam ``A sqrt(B + (1 - B) cos(e)^C exp(-D phi^2))``.
"""
from __future__ import annotations

import copy as _copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from .geometry import angles_of, unit_vector, wavelength

__all__ = ["PatternArray", "generate", "import_pattern", "read_qdant", "write_qdant",
           "GENERATORS"]

QDANT_NS = "http://www.quadriga-channel-model.de"


def _grid(res_deg: float):
    el = np.deg2rad(np.linspace(-90.0, 90.0, int(round(180.0 / res_deg)) + 1))
    az = np.deg2rad(np.linspace(-180.0, 180.0, int(round(360.0 / res_deg)) + 1))
    return el, az


def _lerp(a, b, w, slerp):
    if not slerp:
        return a + (b - a) * w
    ma, mb = np.abs(a), np.abs(b)
    pa = np.angle(a)
    dp = np.angle(b * np.conj(a) + (ma * mb == 0))     # shortest arc
    return (ma + (mb - ma) * w) * np.exp(1j * (pa + w * dp))


@dataclass
class PatternArray:
    """Array antenna defined by sampled element patterns.

    Parameters
    ----------
    e_theta, e_phi:
        Complex field patterns, shape ``(K, n_el, n_az)``: K distinct patterns
        (``element_pattern`` maps the elements to them; by default K equals the
        number of elements).
    elevation, azimuth:
        Grid in radians, ascending; elevation within [-pi/2, pi/2], azimuth
        within [-pi, pi]. The azimuth grid wraps around.
    positions:
        Element positions in metres, local coordinates, shape ``(n_elements, 3)``.
    coupling:
        Complex element-to-port matrix ``(n_elements, n_ports)``; identity when
        ``None``.
    fc:
        Centre frequency in Hz for which the patterns are defined.
    interpolation:
        ``"linear"`` (complex bilinear) or ``"slerp"`` (amplitude linear, phase
        along the shortest arc).
    """

    e_theta: np.ndarray
    e_phi: np.ndarray
    elevation: np.ndarray
    azimuth: np.ndarray
    positions: np.ndarray | None = None
    coupling: np.ndarray | None = None
    fc: float | None = None
    name: str = "pattern-array"
    element_pattern: np.ndarray | None = None
    interpolation: str = "linear"
    _ext: tuple = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.e_theta = np.asarray(self.e_theta, dtype=complex)
        self.e_phi = np.asarray(self.e_phi, dtype=complex)
        if self.e_theta.ndim == 2:
            self.e_theta, self.e_phi = self.e_theta[None], self.e_phi[None]
        if self.e_theta.shape != self.e_phi.shape:
            raise ValueError("e_theta and e_phi need the same shape")
        self.elevation = np.asarray(self.elevation, dtype=float)
        self.azimuth = np.asarray(self.azimuth, dtype=float)
        K, ne, na = self.e_theta.shape
        if (ne, na) != (self.elevation.size, self.azimuth.size):
            raise ValueError("pattern shape must be (K, n_elevation, n_azimuth)")
        if np.any(np.diff(self.elevation) <= 0) or np.any(np.diff(self.azimuth) <= 0):
            raise ValueError("grids must be strictly ascending")
        if self.element_pattern is None:
            n = K if self.positions is None else len(np.atleast_2d(self.positions))
            if n != K and K != 1:
                raise ValueError("give element_pattern when patterns and elements differ")
            self.element_pattern = np.zeros(n, int) if K == 1 else np.arange(K)
        self.element_pattern = np.asarray(self.element_pattern, dtype=int)
        E = self.element_pattern.size
        if self.positions is None:
            self.positions = np.zeros((E, 3))
        self.positions = np.asarray(self.positions, dtype=float).reshape(E, 3)
        if self.coupling is not None:
            self.coupling = np.asarray(self.coupling, dtype=complex).reshape(E, -1)
        if self.interpolation not in ("linear", "slerp"):
            raise ValueError("interpolation must be 'linear' or 'slerp'")
        self._ext = None

    # ---------------------------------------------------------------- basics
    @property
    def n_elements(self) -> int:
        return int(self.element_pattern.size)

    @property
    def n_ports(self) -> int:
        return self.n_elements if self.coupling is None else int(self.coupling.shape[1])

    @property
    def n_patterns(self) -> int:
        return int(self.e_theta.shape[0])

    def _lambda(self):
        if self.fc is None:
            raise ValueError("set PatternArray.fc (carrier frequency) first")
        return wavelength(self.fc)

    def element_positions(self) -> np.ndarray:
        return self.positions.copy()

    def port_weights(self):
        """Element-to-port matrix, or ``None`` for the identity."""
        if self.coupling is None:
            return None
        c = self.coupling
        if c.shape[0] == c.shape[1] and np.allclose(c, np.eye(c.shape[0])):
            return None
        return c

    def with_fc(self, fc: float) -> "PatternArray":
        """Same array at another frequency. Positions stay in metres; the
        patterns are kept (as with measured patterns, QuaDRiGa does the same)."""
        if self.fc == fc:
            return self
        new = _copy.copy(self)
        new.fc = fc
        return new

    def copy(self) -> "PatternArray":
        return _copy.deepcopy(self)

    # ---------------------------------------------------------- interpolation
    def _extended(self):
        if self._ext is None:
            az, et, ep = self.azimuth, self.e_theta, self.e_phi
            if az[-1] - az[0] < 2 * np.pi - 1e-9:   # close the azimuth circle
                az = np.append(az, az[0] + 2 * np.pi)
                et = np.concatenate([et, et[..., :1]], -1)
                ep = np.concatenate([ep, ep[..., :1]], -1)
            self._ext = (az, et, ep)
        return self._ext

    def _interp(self, el, az):
        """Interpolated patterns at elevation/azimuth (rad) of shape ``S``:
        returns two arrays ``S + (K,)``."""
        azg, et, ep = self._extended()
        elg = self.elevation
        el = np.clip(el, elg[0], elg[-1])
        a = (az - azg[0]) % (2 * np.pi) + azg[0]
        a = np.clip(a, azg[0], azg[-1])
        i = np.clip(np.searchsorted(elg, el, side="right") - 1, 0, max(elg.size - 2, 0))
        j = np.clip(np.searchsorted(azg, a, side="right") - 1, 0, azg.size - 2)
        if elg.size > 1:
            wi = ((el - elg[i]) / (elg[i + 1] - elg[i]))[..., None]
            i1 = i + 1
        else:
            wi, i1 = np.zeros(el.shape + (1,)), i
        wj = ((a - azg[j]) / (azg[j + 1] - azg[j]))[..., None]
        slerp = self.interpolation == "slerp"
        out = []
        for P in (et, ep):
            Pm = np.moveaxis(P, 0, -1)                     # (n_el, n_az, K)
            lo = _lerp(Pm[i, j], Pm[i, j + 1], wj, slerp)
            hi = _lerp(Pm[i1, j], Pm[i1, j + 1], wj, slerp)
            out.append(_lerp(lo, hi, wi, slerp))
        return out[0], out[1]

    def field_local(self, theta, phi):
        """Element fields for local zenith ``theta`` and azimuth ``phi`` (rad);
        returns ``(F_theta, F_phi)`` of shape ``S + (n_elements,)``."""
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        ft, fp = self._interp(np.pi / 2 - theta, phi)
        return ft[..., self.element_pattern], fp[..., self.element_pattern]

    def gain_local(self, theta, phi):
        ft, fp = self.field_local(theta, phi)
        return np.abs(ft) ** 2 + np.abs(fp) ** 2

    # the global-coordinate maths is identical to the analytic arrays
    def field_gcs(self, directions, orientation):
        from .antenna import AntennaArray
        return AntennaArray.field_gcs(self, directions, orientation)

    def positions_gcs(self, orientation):
        from .antenna import AntennaArray
        return AntennaArray.positions_gcs(self, orientation)

    # ----------------------------------------------------------- grid tools
    def _grid_dirs(self):
        E, A = np.meshgrid(self.elevation, self.azimuth, indexing="ij")
        return E, A

    def per_element(self) -> "PatternArray":
        """Copy with one pattern per element (no shared patterns)."""
        new = self.copy()
        new.e_theta = self.e_theta[self.element_pattern]
        new.e_phi = self.e_phi[self.element_pattern]
        new.element_pattern = np.arange(self.n_elements)
        new._ext = None
        return new

    def set_grid(self, azimuth_deg=None, elevation_deg=None, res_deg: float | None = None):
        """Resample the patterns on a new grid (degrees, or a resolution)."""
        if res_deg is not None:
            el, az = _grid(res_deg)
        else:
            el = self.elevation if elevation_deg is None else np.deg2rad(np.asarray(elevation_deg, float))
            az = self.azimuth if azimuth_deg is None else np.deg2rad(np.asarray(azimuth_deg, float))
        E, A = np.meshgrid(el, az, indexing="ij")
        ft, fp = self._interp(E, A)
        new = _copy.copy(self)
        new.e_theta, new.e_phi = np.moveaxis(ft, -1, 0), np.moveaxis(fp, -1, 0)
        new.elevation, new.azimuth, new._ext = el, az, None
        return new

    # --------------------------------------------------------- gain analysis
    def _solid_weights(self):
        el, az = self.elevation, self.azimuth
        we = np.gradient(el) if el.size > 1 else np.array([np.pi])
        wa = np.gradient(az) if az.size > 1 else np.array([2 * np.pi])
        if az[-1] - az[0] >= 2 * np.pi - 1e-9 and az.size > 1:   # duplicate seam
            wa = wa.copy()
            wa[0] = wa[-1] = (az[1] - az[0]) / 2 + (az[-1] - az[-2]) / 2
            wa[0] /= 2
            wa[-1] /= 2
        w = np.cos(el)[:, None] * we[:, None] * wa[None, :]
        return w * (4 * np.pi / w.sum())

    def directivity_dbi(self) -> np.ndarray:
        """Directivity of every element (dBi): peak power over the mean."""
        P = np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2       # (K, el, az)
        w = self._solid_weights()
        mean = (P * w).sum((1, 2)) / (4 * np.pi)
        d = 10 * np.log10(P.max((1, 2)) / np.maximum(mean, 1e-300))
        return d[self.element_pattern]

    def gain_dbi(self) -> np.ndarray:
        """Peak gain of every element (dBi) as the patterns stand."""
        P = np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2
        return (10 * np.log10(P.max((1, 2)) + 1e-300))[self.element_pattern]

    def normalize_gain(self, gain_dbi=None) -> "PatternArray":
        """Scale each pattern so its radiated power integrates to 4 pi (gain =
        directivity), or so its peak equals ``gain_dbi``."""
        new = self.copy()
        P = np.abs(new.e_theta) ** 2 + np.abs(new.e_phi) ** 2
        if gain_dbi is None:
            s = 4 * np.pi / np.maximum((P * self._solid_weights()).sum((1, 2)), 1e-300)
        else:
            s = 10 ** (np.asarray(gain_dbi, float) / 10) / np.maximum(P.max((1, 2)), 1e-300)
            s = np.broadcast_to(s, (new.n_patterns,))
        new.e_theta = new.e_theta * np.sqrt(s)[:, None, None]
        new.e_phi = new.e_phi * np.sqrt(s)[:, None, None]
        new._ext = None
        return new

    def beamwidth(self, element: int = 0):
        """Azimuth and elevation half-power beamwidths (deg) through the peak
        of one element, and the pointing direction (azimuth, elevation, deg)."""
        k = self.element_pattern[element]
        fine = self.set_grid(res_deg=0.25) if self.azimuth.size < 721 else self
        Pk = np.abs(fine.e_theta[k]) ** 2 + np.abs(fine.e_phi[k]) ** 2
        i, j = np.unravel_index(np.argmax(Pk), Pk.shape)
        half = Pk[i, j] / 2
        w_az = _hpbw(Pk[i, :], fine.azimuth, j, half, full=360.0)
        w_el = _hpbw(Pk[:, j], fine.elevation, i, half, full=180.0)
        return dict(azimuth=w_az, elevation=w_el,
                    pointing=(float(np.rad2deg(fine.azimuth[j])), float(np.rad2deg(fine.elevation[i]))))

    # ------------------------------------------------------ array operations
    def append(self, other: "PatternArray") -> "PatternArray":
        """Array holding the elements of both (ports stacked, block coupling)."""
        o = other if np.array_equal(other.elevation, self.elevation) and \
            np.array_equal(other.azimuth, self.azimuth) else \
            other.set_grid(np.rad2deg(self.azimuth), np.rad2deg(self.elevation))
        new = self.copy()
        new.e_theta = np.concatenate([self.e_theta, o.e_theta])
        new.e_phi = np.concatenate([self.e_phi, o.e_phi])
        new.element_pattern = np.concatenate([self.element_pattern,
                                              o.element_pattern + self.n_patterns])
        new.positions = np.vstack([self.positions, o.positions])
        if self.coupling is None and o.coupling is None:
            new.coupling = None
        else:
            a = self.coupling if self.coupling is not None else np.eye(self.n_elements)
            b = o.coupling if o.coupling is not None else np.eye(o.n_elements)
            c = np.zeros((a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]), complex)
            c[:a.shape[0], :a.shape[1]] = a
            c[a.shape[0]:, a.shape[1]:] = b
            new.coupling = c
        new._ext = None
        return new

    def sub_array(self, elements) -> "PatternArray":
        """Array with the given elements (ports that feed none of them dropped)."""
        idx = np.atleast_1d(np.asarray(elements, int))
        new = self.copy()
        new.element_pattern = self.element_pattern[idx]
        new.positions = self.positions[idx]
        if self.coupling is not None:
            c = self.coupling[idx]
            keep = np.any(np.abs(c) > 0, axis=0)
            new.coupling = c[:, keep]
        return new

    def copy_element(self, source: int, target) -> "PatternArray":
        """Give ``target`` element(s) the pattern of ``source`` (positions kept)."""
        new = self.copy()
        t = np.atleast_1d(np.asarray(target, int))
        if np.any(t >= self.n_elements):   # grow the array
            n = int(t.max()) + 1
            extra = n - self.n_elements
            new.element_pattern = np.concatenate([new.element_pattern, np.zeros(extra, int)])
            new.positions = np.vstack([new.positions, np.zeros((extra, 3))])
            if new.coupling is not None:
                c = np.zeros((n, new.coupling.shape[1] + extra), complex)
                c[:self.n_elements, :new.coupling.shape[1]] = new.coupling
                c[self.n_elements:, new.coupling.shape[1]:] = np.eye(extra)
                new.coupling = c
        new.element_pattern[t] = self.element_pattern[source]
        return new

    def rotate(self, x_deg: float = 0.0, y_deg: float = 0.0, z_deg: float = 0.0,
               usage: str = "both") -> "PatternArray":
        """Rotate the patterns (and element positions) about the local x, y and
        z axes, applied in that order (degrees, right-handed).

        ``usage``: ``"both"`` rotates pattern and polarization, ``"pattern"``
        moves the radiation pattern but keeps each element's polarization
        ratio, ``"polarization"`` only turns the polarization (x-axis rotation,
        e.g. a slant), keeping the power pattern."""
        if usage not in ("both", "pattern", "polarization"):
            raise ValueError("usage must be 'both', 'pattern' or 'polarization'")
        cx, sx = np.cos(np.deg2rad(x_deg)), np.sin(np.deg2rad(x_deg))
        cy, sy = np.cos(np.deg2rad(y_deg)), np.sin(np.deg2rad(y_deg))
        cz, sz = np.cos(np.deg2rad(z_deg)), np.sin(np.deg2rad(z_deg))
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        E, A = self._grid_dirs()
        d = unit_vector(np.pi / 2 - E, A)                     # grid directions
        single = self.copy()
        single.element_pattern = np.arange(self.n_patterns)
        single.positions = np.zeros((self.n_patterns, 3))
        single._ext = None
        ft, fp = single.field_gcs(d, R)                     # (el, az, K)
        if usage == "polarization":
            # power pattern unchanged; polarization turned as by R at every direction
            t0, f0 = single.field_local(np.pi / 2 - E, A)
            p_old = np.abs(t0) ** 2 + np.abs(f0) ** 2
            ft2, fp2 = single.field_gcs(d, Rx)       # polarization turned about boresight
            p2 = np.abs(ft2) ** 2 + np.abs(fp2) ** 2
            s = np.sqrt(p_old / np.maximum(p2, 1e-300))
            ft, fp = ft2 * s, fp2 * s
        elif usage == "pattern":
            p_new = np.abs(ft) ** 2 + np.abs(fp) ** 2
            # keep the polarization ratio of the unrotated element at the source direction
            dl = np.einsum("ji,...j->...i", R, d)
            ts, ps = angles_of(dl)
            ft0, fp0 = single.field_local(ts, ps)
            n0 = np.sqrt(np.maximum(np.abs(ft0) ** 2 + np.abs(fp0) ** 2, 1e-300))
            ft, fp = ft0 / n0 * np.sqrt(p_new), fp0 / n0 * np.sqrt(p_new)
        new = self.copy()
        new.e_theta, new.e_phi = np.moveaxis(ft, -1, 0), np.moveaxis(fp, -1, 0)
        if usage != "polarization":
            new.positions = self.positions @ R.T
        new._ext = None
        return new

    def combine(self) -> "PatternArray":
        """Virtual pattern of each port: element patterns, positions (phase)
        and coupling folded into one pattern per port at the array origin."""
        lam = self._lambda()
        E, A = self._grid_dirs()
        d = unit_vector(np.pi / 2 - E, A)
        ft, fp = self.field_local(np.pi / 2 - E, A)                    # (el, az, Ne)
        ph = np.exp(1j * 2 * np.pi / lam * np.einsum("...k,ek->...e", d, self.positions))
        W = self.coupling if self.coupling is not None else np.eye(self.n_elements)
        vt = np.einsum("...e,ep->...p", ft * ph, W)
        vp = np.einsum("...e,ep->...p", fp * ph, W)
        return PatternArray(np.moveaxis(vt, -1, 0), np.moveaxis(vp, -1, 0), self.elevation,
                            self.azimuth, fc=self.fc, name=self.name + " (combined)",
                            interpolation=self.interpolation)

    # ------------------------------------------------------------- QDANT I/O
    def write_qdant(self, path, array_id: int = 1):
        write_qdant(path, [self])


def _hpbw(cut, grid, c, half, full):
    above = cut >= half
    lo = c
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = c
    while hi < cut.size - 1 and above[hi + 1]:
        hi += 1
    if lo == 0 and hi == cut.size - 1:
        return full

    def edge(a, b):
        return grid[a] + (grid[b] - grid[a]) * (cut[a] - half) / (cut[a] - cut[b])
    left = edge(lo, lo - 1) if lo > 0 else grid[lo]
    right = edge(hi, hi + 1) if hi < cut.size - 1 else grid[hi]
    return float(np.rad2deg(abs(right - left)))


# =========================================================================== #
# Generators
# =========================================================================== #

def _from_fields(fn, res_deg, positions=None, coupling=None, fc=None, name="", pattern_index=None,
                 normalize=True):
    """Build a PatternArray from ``fn(theta, phi) -> (F_theta, F_phi)`` of shape
    S + (K,) on a regular grid."""
    el, az = _grid(res_deg)
    E, A = np.meshgrid(el, az, indexing="ij")
    ft, fp = fn(np.pi / 2 - E, A)
    ft = np.broadcast_to(np.asarray(ft, complex), np.broadcast(ft, fp).shape)
    fp = np.broadcast_to(np.asarray(fp, complex), ft.shape)
    if ft.ndim == 2:
        ft, fp = ft[..., None], fp[..., None]
    arr = PatternArray(np.moveaxis(ft, -1, 0).copy(), np.moveaxis(fp, -1, 0).copy(), el, az,
                       positions=positions, coupling=coupling, fc=fc, name=name,
                       element_pattern=pattern_index)
    return arr.normalize_gain() if normalize else arr


def _slant(g, zeta_deg):
    """Field components of a power pattern ``g`` with polarization slant zeta
    (TR 38.901 polarized-antenna model 2)."""
    z = np.deg2rad(np.atleast_1d(zeta_deg))
    s = np.sqrt(g)[..., None]
    return s * np.cos(z), s * np.sin(z)


def gen_omni(res_deg=1.0, fc=None):
    """Isotropic, vertically polarized element: unit gain in every direction (a PatternArray with one element)."""
    return _from_fields(lambda t, p: (np.ones_like(t), np.zeros_like(t)), res_deg, fc=fc, name="omni")


def gen_dipole(res_deg=1.0, fc=None):
    """Short (Hertzian) vertical dipole, 1.76 dBi."""
    return _from_fields(lambda t, p: (np.sin(t), 0 * t), res_deg, fc=fc, name="dipole")


def gen_half_wave_dipole(res_deg=1.0, fc=None):
    """Half-wave vertical dipole, cos(pi/2 cos t) / sin t, 2.15 dBi."""
    def f(t, p):
        s = np.where(np.abs(np.sin(t)) < 1e-9, 1e-9, np.sin(t))
        return np.cos(np.pi / 2 * np.cos(t)) / s, 0 * t
    return _from_fields(f, res_deg, fc=fc, name="half-wave-dipole")


def parametric_params(hpbw_az_deg=90.0, hpbw_el_deg=90.0, rear_gain=0.0):
    """B, C, D of the parametric beam for given half-power widths and rear
    gain (linear, below 0.5): half power is reached at +/- hpbw/2 in the
    horizontal and the boresight vertical cuts."""
    B = float(rear_gain)
    if not 0 <= B < 0.5:
        raise ValueError("rear_gain must be in [0, 0.5)")
    q = np.log((0.5 - B) / (1 - B))
    D = -q / (np.deg2rad(hpbw_az_deg) / 2) ** 2
    C = q / np.log(np.cos(np.deg2rad(hpbw_el_deg) / 2))
    return B, C, D


def gen_parametric(A=1.0, B=0.0, C=1.0, D=1.0, res_deg=1.0, fc=None, normalize=False):
    """E_theta = A sqrt(B + (1 - B) cos(e)^C exp(-D phi^2)), e = elevation."""
    def f(t, p):
        e = np.pi / 2 - t
        return A * np.sqrt(B + (1 - B) * np.maximum(np.cos(e), 0) ** C * np.exp(-D * p ** 2)), 0 * t
    return _from_fields(f, res_deg, fc=fc, name="parametric", normalize=normalize)


def gen_custom(hpbw_az_deg=90.0, hpbw_el_deg=90.0, rear_gain=0.0, res_deg=1.0, fc=None):
    """Directional element with given half-power widths and rear gain,
    normalised to unit radiated power (gain = directivity)."""
    B, C, D = parametric_params(hpbw_az_deg, hpbw_el_deg, rear_gain)
    a = gen_parametric(1.0, B, C, D, res_deg, fc, normalize=True)
    a.name = "custom"
    return a


def gen_patch(res_deg=1.0, fc=None):
    """Patch element with 90 deg half-power widths in azimuth and elevation."""
    a = gen_custom(90.0, 90.0, 0.0, res_deg, fc)
    a.name = "patch"
    return a


def _g_3gpp(t, p, hpbw=65.0, sla=30.0, am=30.0, gmax=8.0):
    th, ph = np.rad2deg(t), np.rad2deg((p + np.pi) % (2 * np.pi) - np.pi)
    av = -np.minimum(12 * ((th - 90) / hpbw) ** 2, sla)
    ah = -np.minimum(12 * (ph / hpbw) ** 2, am)
    return 10 ** ((-np.minimum(-(av + ah), am) + gmax) / 10)


def gen_3gpp_macro(hpbw_az_deg=70.0, hpbw_el_deg=10.0, front_back_db=25.0, tilt_deg=15.0,
                   sla_v_db=20.0, res_deg=1.0, fc=None):
    """Sector antenna of TR 36.814 Table A.2.1.1-2:
    A(phi, theta) = -min(-(A_H + A_V), A_m), A_H = -min(12 (phi/phi_3dB)^2, A_m),
    A_V = -min(12 ((theta - theta_tilt)/theta_3dB)^2, SLA_v), with theta the
    angle below the horizon (a positive tilt points the beam down).
    Normalised to unit radiated power."""
    def f(t, p):
        below = np.rad2deg(t) - 90.0
        ph = np.rad2deg((p + np.pi) % (2 * np.pi) - np.pi)
        ah = -np.minimum(12 * (ph / hpbw_az_deg) ** 2, front_back_db)
        av = -np.minimum(12 * ((below - tilt_deg) / hpbw_el_deg) ** 2, sla_v_db)
        a = -np.minimum(-(ah + av), front_back_db)
        return np.sqrt(10 ** (a / 10)), 0 * t
    a = _from_fields(f, res_deg, fc=fc, name="3gpp-macro")
    return a


_POL36873 = {1: ([0.0], False), 2: ([0.0, 90.0], False), 3: ([45.0, -45.0], False),
             4: ([0.0], True), 5: ([0.0, 90.0], True), 6: ([45.0, -45.0], True)}


def _panel(M, N, slants, dv, dh, lam, y0=0.0, z0=0.0):
    pos, pat = [], []
    for n in range(N):
        for m in range(M):
            for k in range(len(slants)):
                pos.append((0.0, y0 + (n - (N - 1) / 2) * dh * lam, z0 + ((M - 1) / 2 - m) * dv * lam))
                pat.append(k)
    return pos, pat


def gen_3gpp_3d(M=1, N=1, fc=3.5e9, pol=1, tilt_deg=0.0, spacing=0.5, res_deg=1.0,
                Mg=1, Ng=1, dgv=None, dgh=None, element="3gpp"):
    """TR 36.873 / TR 38.901 Sec. 7.3 uniform rectangular panel(s) of M x N
    elements (Mg x Ng panels for the multi-panel array of TR 38.901).

    ``pol``: 1 = V, 2 = V/H, 3 = +/-45 deg (K = 1: one port per element);
    4-6 the same with K = M: each column of M elements feeds one port with
    the electrical downtilt ``tilt_deg`` (TR 36.873 Sec. 7.1.1)."""
    lam = wavelength(fc)
    slants, km = _POL36873[int(pol)]
    dgv = M * spacing if dgv is None else dgv
    dgh = N * spacing if dgh is None else dgh
    pos, pat = [], []
    for ng in range(Ng):
        for mg in range(Mg):
            p, k = _panel(M, N, slants, spacing, spacing, lam,
                          (ng - (Ng - 1) / 2) * dgh * lam, ((Mg - 1) / 2 - mg) * dgv * lam)
            pos += p
            pat += k
    gfn = _g_3gpp if element == "3gpp" else (lambda t, p: np.ones_like(t))
    arr = _from_fields(lambda t, p: _slant(gfn(t, p), slants), res_deg, positions=np.array(pos),
                       fc=fc, name="3gpp-mmw" if Mg * Ng > 1 else "3gpp-3d",
                       pattern_index=np.array(pat), normalize=False)
    if km:   # column sub-arrays with electrical tilt
        P = len(slants)
        E = len(pos)
        W = np.zeros((E, E // M), complex)
        t = np.deg2rad(tilt_deg)
        e = 0
        for c in range(Mg * Ng * N):
            for m in range(M):
                for k in range(P):
                    W[e, c * P + k] = np.exp(-1j * 2 * np.pi * m * spacing * np.sin(t)) / np.sqrt(M)
                    e += 1
        arr.coupling = W
    return arr


def gen_3gpp_mmw(M=4, N=4, fc=28e9, pol=3, tilt_deg=0.0, spacing=0.5, Mg=2, Ng=2,
                 dgv=None, dgh=None, res_deg=1.0):
    """TR 38.901 Sec. 7.3 multi-panel array (Mg x Ng panels of M x N elements)."""
    return gen_3gpp_3d(M, N, fc, pol, tilt_deg, spacing, res_deg, Mg, Ng, dgv, dgh)


def gen_xpol(res_deg=1.0, fc=None):
    """Two isotropic elements, vertical and horizontal."""
    return _from_fields(lambda t, p: _slant(np.ones_like(t), [0.0, 90.0]), res_deg, fc=fc,
                        name="xpol", normalize=False)


def _crossed_dipoles(t, p):
    s = np.sqrt(1.5)
    ft = np.stack([s * np.sin(t), s * np.cos(t) * np.sin(p)], -1)   # z- and y-directed dipoles
    fp = np.stack([0 * t, s * np.cos(p)], -1)
    return ft, fp


def gen_circular_dipole(kind="lhcp", res_deg=1.0, fc=None):
    """Two crossed short dipoles (vertical, horizontal) fed with a +/-90 deg
    phase difference: ``"lhcp"`` (+90), ``"rhcp"`` (-90) or ``"lhcp-rhcp"``
    (two ports)."""
    a = _from_fields(_crossed_dipoles, res_deg, fc=fc, name=f"{kind}-dipole", normalize=False)
    cp = {"lhcp": [[1], [1j]], "rhcp": [[1], [-1j]], "lhcp-rhcp": [[1, 1], [1j, -1j]]}
    if kind not in cp:
        raise ValueError("kind must be 'lhcp', 'rhcp' or 'lhcp-rhcp'")
    a.coupling = np.array(cp[kind], complex) / np.sqrt(2)
    return a


def gen_ula(n=2, spacing_m=0.1, res_deg=1.0, fc=None):
    """Uniform linear array of ``n`` vertical omni elements along local y."""
    pos = np.zeros((n, 3))
    pos[:, 1] = (np.arange(n) - (n - 1) / 2) * spacing_m
    return _from_fields(lambda t, p: (np.ones_like(t), np.zeros_like(t)), res_deg, positions=pos,
                        fc=fc, name=f"ula{n}", pattern_index=np.zeros(n, int))


def gen_multi(n=8, spacing=0.5, tilt_deg=0.0, element: "PatternArray | None" = None, fc=3.5e9,
              res_deg=1.0):
    """``n`` copies of an element stacked vertically and fed as one port with
    electrical downtilt (positive = down)."""
    el = element if element is not None else gen_3gpp_3d(1, 1, fc, 1, res_deg=res_deg)
    lam = wavelength(fc)
    out = el.sub_array([0])
    out.coupling = None
    out.positions = np.zeros((1, 3))
    for _ in range(n - 1):
        out = out.append(el.sub_array([0]))
    out.positions = np.zeros((n, 3))
    out.positions[:, 2] = ((n - 1) / 2 - np.arange(n)) * spacing * lam
    t = np.deg2rad(tilt_deg)
    out.coupling = (np.exp(-1j * 2 * np.pi * np.arange(n) * spacing * np.sin(t)) / np.sqrt(n))[:, None]
    out.fc, out.name = fc, "multi"
    return out


def gen_parabolic(radius_m=0.15, fc=20e9, sidelobe_db=-40.0, pol=1, res_deg=0.5):
    """Ideal circular aperture (TR 38.811 Sec. 6.4.1 pattern, 100 % efficiency):
    G = (pi D / lambda)^2 * 4 |J1(ka sin t)/(ka sin t)|^2, floored at
    ``sidelobe_db`` below the peak, rear half floored too.

    ``pol``: 1 V, 2 H, 3 LHCP, 4 RHCP, 5 dual LHCP/RHCP (two ports)."""
    from .ntn import bessel_j1
    lam = wavelength(fc)
    ka = 2 * np.pi / lam * radius_m
    g0 = (2 * np.pi * radius_m / lam) ** 2

    def gain(t, p):
        d = unit_vector(t, p)
        off = np.arccos(np.clip(d[..., 0], -1, 1))          # angle from boresight (+x)
        x = ka * np.sin(off)
        small = np.abs(x) < 1e-6
        xs = np.where(small, 1.0, x)
        g = np.where(small, 1.0, 4 * np.abs(bessel_j1(xs) / xs) ** 2)
        g = np.where(off > np.pi / 2, 0.0, g)
        return g0 * np.maximum(g, 10 ** (sidelobe_db / 10))

    def f(t, p):
        s = np.sqrt(gain(t, p))
        if pol == 1:
            return s, 0 * s
        if pol == 2:
            return 0 * s, s
        r = s / np.sqrt(2)
        if pol == 3:
            return r + 0j, 1j * r
        if pol == 4:
            return r + 0j, -1j * r
        return np.stack([r + 0j, r + 0j], -1), np.stack([1j * r, -1j * r], -1)
    return _from_fields(f, res_deg, fc=fc, name="parabolic", normalize=False)


_VEH_LOCS = ("front-bumper", "front-rooftop", "rear-rooftop", "rear-bumper")


def _vehicle_db(e, t, ph):
    """TR 37.885 Option-2 pattern (dB) from its vertical and horizontal cuts,
    combined with the summing method of Table 6.1.4-10A. ``ph`` is the car
    azimuth (0 = back, pi = front), ``t`` the zenith angle."""
    def vert(rows, x):
        return sum(a * np.sin(b * (np.pi / 2 - x) + c) for a, b, c in rows)

    def hor(x):
        return e["horizontal_a0"] + sum(a * np.cos(k * x) + b * np.sin(k * x)
                                        for k, (a, b) in enumerate(e["horizontal_ab"], 1))

    g1 = lambda x: vert(e["vertical_phi1"], x)  # noqa: E731  cut at phi = 0 (back)
    g2 = lambda x: vert(e["vertical_phi2"], x)  # noqa: E731  cut at phi = pi (front)
    t1 = np.where(t <= np.pi / 2, t, np.pi - t)
    t2 = np.abs(t - np.pi / 2)
    p1 = np.where(ph <= np.pi, ph, 2 * np.pi - ph)
    p2 = np.abs(ph - np.pi)
    gt1 = np.where(t <= np.pi / 2, (g1(0.0) + g2(0.0)) / 2, (g1(np.pi) + g2(np.pi)) / 2)
    wt = t1 * t2 / np.maximum(t1 + t2, 1e-12) ** 2
    wp = p1 * p2 / np.maximum(p1 + p2, 1e-12) ** 2
    num = (p1 * g2(t) + p2 * g1(t)) * wt + (t1 * hor(ph) + t2 * gt1) * wp
    den = (p1 + p2) * wt + (t1 + t2) * wp
    # on the four "poles" of the weighting (theta = 0, pi/2, pi with phi = 0, pi) both
    # weights vanish: fall back to the cut that passes through the point
    at_h = np.isclose(t2, 0.0)
    fallback = np.where(at_h, hor(ph), np.where(np.isclose(p1, 0.0), g1(t), g2(t)))
    return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), fallback)


def gen_vehicular(option: int = 2, location: str = "front-rooftop", fc: float = 5.9e9,
                  vehicle_type: int = 2, pol: int = 1, res_deg: float = 1.0,
                  normalize: bool = True):
    """Vehicle-mounted antenna element of TR 37.885 Sec. 6.1.4.

    ``option=1`` (Tables 6.1.4-8): the parametric pattern
    A = -min(-(A_V + A_H), A_m) with A_V = -min(12 ((theta - 90)/theta_3dB)^2, SLA_V);
    below 6 GHz (``fc`` <= 7 GHz) theta_3dB = 90, SLA_V = 20 dB and A_H = 0 for
    vehicle type 2 (rooftop, omni) or phi_3dB = 120, A_m = 20 dB for types 1 and 3
    (front/rear); at 30/63 GHz theta_3dB = phi_3dB = 90, SLA_V = A_m = 25 dB.
    ``location`` ``"front-*"``/``"rear-*"`` points a directional pattern to the
    front or back.

    ``option=2`` (Tables 6.1.4-10A..D, 6 GHz; 6.1.4-11A..D, 30/63 GHz): the
    self-blockage-aware patterns of the four mounting locations
    (:data:`_VEH_LOCS`), built from their published vertical and horizontal
    cuts with the summing method of Table 6.1.4-10A.

    The local x-axis is the front of the car (orient the element with the
    vehicle's heading). ``pol`` 1 = vertical, 2 = V/H, 3 = +/-45 deg slants.
    With ``normalize`` the element radiates unit power (the pattern's own
    directivity); otherwise the peak is the spec's maximum directional gain.
    """
    hi = fc > 7e9
    slants = {1: [0.0], 2: [0.0, 90.0], 3: [45.0, -45.0]}[pol]
    loc = location.lower()
    if option == 1:
        front = not loc.startswith("rear")
        th3, sla = (90.0, 25.0) if hi else (90.0, 20.0)
        ph3, am = (90.0, 25.0) if hi else (120.0, 20.0)
        omni_h = (not hi) and vehicle_type == 2
        gmax = 5.0 if hi else 3.0

        def g_db(t, p):
            av = -np.minimum(12 * ((np.rad2deg(t) - 90.0) / th3) ** 2, sla)
            pp = np.rad2deg((p + (0.0 if front else np.pi) + np.pi) % (2 * np.pi) - np.pi)
            ah = 0.0 * pp if omni_h else -np.minimum(12 * (pp / ph3) ** 2, am)
            return -np.minimum(-(av + ah), am if not omni_h else sla)
        name = f"vehicular-opt1-{'front' if front else 'rear'}"
    elif option == 2:
        if loc not in _VEH_LOCS:
            raise ValueError(f"location must be one of {_VEH_LOCS}")
        import json
        from importlib import resources
        with resources.files("propagon.data").joinpath("tr37885_tables.json").open() as fh:
            e = json.load(fh)["vehicle_patterns"]["30-63GHz" if hi else "6GHz"][loc]
        gmax = e["max_gain_dbi"]

        def g_db(t, p):          # local phi = 0 is the car front = car azimuth pi
            return _vehicle_db(e, t, (p + np.pi) % (2 * np.pi))
        name = f"vehicular-{loc}"
    else:
        raise ValueError("option must be 1 or 2")

    def f(t, p):
        return _slant(10 ** (g_db(t, p) / 10), slants)
    arr = _from_fields(f, res_deg, positions=np.zeros((len(slants), 3)), fc=fc, name=name,
                       normalize=normalize)
    if not normalize:
        peak = np.max(np.abs(arr.e_theta) ** 2 + np.abs(arr.e_phi) ** 2)
        scale = np.sqrt(10 ** (gmax / 10) / peak)
        arr.e_theta = arr.e_theta * scale
        arr.e_phi = arr.e_phi * scale
    return arr


GENERATORS = {
    "omni": gen_omni, "dipole": gen_dipole, "short-dipole": gen_dipole,
    "half-wave-dipole": gen_half_wave_dipole, "patch": gen_patch, "custom": gen_custom,
    "parametric": gen_parametric, "multi": gen_multi, "3gpp-macro": gen_3gpp_macro,
    "3gpp-3d": gen_3gpp_3d, "3gpp-mmw": gen_3gpp_mmw, "parabolic": gen_parabolic,
    "xpol": gen_xpol,
    "lhcp-dipole": lambda **k: gen_circular_dipole("lhcp", **k),
    "rhcp-dipole": lambda **k: gen_circular_dipole("rhcp", **k),
    "lhcp-rhcp-dipole": lambda **k: gen_circular_dipole("lhcp-rhcp", **k),
    "ula2": lambda **k: gen_ula(2, **k), "ula4": lambda **k: gen_ula(4, **k),
    "ula8": lambda **k: gen_ula(8, **k),
    "vehicular": gen_vehicular,
}


def generate(kind: str, **kw) -> PatternArray:
    """Build a predefined array: one of :data:`GENERATORS` (keyword arguments
    go to the generator)."""
    if kind not in GENERATORS:
        raise ValueError(f"unknown array type {kind!r}; choose from {sorted(GENERATORS)}")
    return GENERATORS[kind](**kw)


def from_array(array, fc: float | None = None, res_deg: float = 1.0) -> PatternArray:
    """Sample an analytic :class:`~propagon.antenna.AntennaArray` into a
    :class:`PatternArray` (same positions and port weights)."""
    a = array.with_fc(fc) if fc is not None else array
    el, az = _grid(res_deg)
    E, A = np.meshgrid(el, az, indexing="ij")
    ft, fp = a.field_local(np.pi / 2 - E, A)
    W = a.port_weights()
    return PatternArray(np.moveaxis(ft, -1, 0).astype(complex), np.moveaxis(fp, -1, 0).astype(complex),
                        el, az, positions=a.element_positions(), coupling=W, fc=a.fc,
                        name=f"{getattr(a, 'element', 'array')}")


def import_pattern(f_theta, f_phi=None, azimuth=None, elevation=None, fc=None, positions=None,
                   name="imported") -> PatternArray:
    """Array from measured field patterns, shape ``(n_el, n_az)`` or
    ``(n_el, n_az, n_elements)``; grids in radians (default 1 deg, full
    sphere). Elevation may also be given as zenith angle (0..pi), it is then
    converted."""
    ft = np.asarray(f_theta, complex)
    if ft.ndim == 2:
        ft = ft[..., None]
    fp = np.zeros_like(ft) if f_phi is None else np.asarray(f_phi, complex).reshape(ft.shape)
    el0, az0 = _grid(1.0)
    el = el0 if elevation is None else np.asarray(elevation, float)
    az = az0 if azimuth is None else np.asarray(azimuth, float)
    if el.min() >= 0 and el.max() > np.pi / 2 + 1e-9:     # zenith angles given
        el = np.pi / 2 - el
    az = (az + np.pi) % (2 * np.pi) - np.pi
    az[np.isclose(az, -np.pi) & (np.arange(az.size) == az.size - 1)] = np.pi
    oe, oa = np.argsort(el), np.argsort(az, kind="stable")
    ft, fp = ft[oe][:, oa], fp[oe][:, oa]
    el, az = el[oe], az[oa]
    keep = np.concatenate([[True], np.diff(az) > 1e-12])
    return PatternArray(np.moveaxis(ft[:, keep], -1, 0), np.moveaxis(fp[:, keep], -1, 0), el,
                        az[keep], positions=positions, fc=fc, name=name)


# =========================================================================== #
# QDANT XML exchange format
# =========================================================================== #

def _fmt(x):
    return " ".join(f"{v:.6g}" for v in np.ravel(x))


def _rows(M):
    return "\n" + "\n".join(_fmt(r) for r in M) + "\n"


def write_qdant(path, arrays, layout=None):
    """Write arrays to a QDANT XML file (fields as magnitude in dB and phase
    in degrees; elevation rows from -90 to 90 deg)."""
    ET.register_namespace("", QDANT_NS)
    root = ET.Element(f"{{{QDANT_NS}}}qdant")
    add_qdant_elements(root, arrays, layout)
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def add_qdant_elements(root, arrays, layout=None):
    """Append the ``layout`` and ``arrayant`` elements of a QDANT file to the XML element
    ``root`` (also used to embed antennas in KML files)."""
    arrays = arrays if isinstance(arrays, (list, tuple)) else [arrays]
    lay = ET.SubElement(root, f"{{{QDANT_NS}}}layout")
    lay.text = " ".join(str(i + 1) for i in range(len(arrays))) if layout is None else layout
    for i, a in enumerate(arrays):
        a = a.per_element()
        node = ET.SubElement(root, f"{{{QDANT_NS}}}arrayant", id=str(i + 1))

        def sub(tag, text, **att):
            e = ET.SubElement(node, f"{{{QDANT_NS}}}{tag}", **att)
            e.text = text
        sub("name", a.name)
        if a.fc is not None:
            sub("CenterFrequency", f"{a.fc:.12g}")
        sub("NoElements", str(a.n_elements))
        sub("ElementPosition", " ".join(",".join(f"{v:.9g}" for v in p) for p in a.positions))
        sub("ElevationGrid", _fmt(np.rad2deg(a.elevation)))
        sub("AzimuthGrid", _fmt(np.rad2deg(a.azimuth)))
        C = a.coupling if a.coupling is not None else np.eye(a.n_elements)
        sub("CouplingAbs", " ".join(",".join(f"{v:.9g}" for v in col) for col in np.abs(C).T))
        sub("CouplingPhase", " ".join(",".join(f"{v:.9g}" for v in col) for col in np.rad2deg(np.angle(C)).T))
        for e in range(a.n_elements):
            for comp, P in (("Etheta", a.e_theta[e]), ("Ephi", a.e_phi[e])):
                if not np.any(np.abs(P) > 0):
                    continue
                sub(comp + "Mag", _rows(20 * np.log10(np.maximum(np.abs(P), 1e-30))), el=str(e + 1))
                if np.any(np.abs(np.angle(P)) > 0):
                    sub(comp + "Phase", _rows(np.rad2deg(np.angle(P))), el=str(e + 1))


def _local(tag):
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def _floats(text):
    return np.array([float(v) for v in text.replace(",", " ").split()], float)


def read_qdant(path):
    """Read a QDANT XML file; returns ``(arrays, layout)`` where ``arrays`` is
    a list of :class:`PatternArray` in file order and ``layout`` the layout
    text (or ``None``). Magnitudes below -300 dB count as zero. ``path`` may also be an
    XML element that contains the antennas."""
    root = path if isinstance(path, ET.Element) else ET.parse(path).getroot()
    layout, out = None, []
    for node in root.iter():
        if _local(node.tag) == "layout":
            layout = (node.text or "").strip()
        if _local(node.tag) != "arrayant":
            continue
        kids = {}
        fields = {}
        for k in node:
            t = _local(k.tag)
            if t in ("EthetaMag", "EthetaPhase", "EphiMag", "EphiPhase"):
                fields[(t, int(k.get("el", "1")))] = k.text or ""
            else:
                kids[t] = (k.text or "").strip()
        el = np.deg2rad(_floats(kids["ElevationGrid"]))
        az = np.deg2rad(_floats(kids["AzimuthGrid"]))
        n = int(kids.get("NoElements", "1"))
        fc = float(kids["CenterFrequency"]) if "CenterFrequency" in kids else 300e6
        pos = np.zeros((n, 3))
        if kids.get("ElementPosition"):
            pos = np.array([[float(v) for v in s.split(",")] for s in kids["ElementPosition"].split()])
        C = None
        if kids.get("CouplingAbs"):
            mag = np.array([[float(v) for v in s.split(",")] for s in kids["CouplingAbs"].split()]).T
            ph = np.zeros_like(mag)
            if kids.get("CouplingPhase"):
                ph = np.array([[float(v) for v in s.split(",")] for s in kids["CouplingPhase"].split()]).T
            C = mag * np.exp(1j * np.deg2rad(ph))
        ft = np.zeros((n, el.size, az.size), complex)
        fp = np.zeros_like(ft)
        for e in range(n):
            for comp, tgt in (("Etheta", ft), ("Ephi", fp)):
                m = fields.get((comp + "Mag", e + 1))
                if m is None:
                    continue
                mag = 10 ** (_floats(m).reshape(el.size, az.size) / 20)
                mag[mag < 1e-15] = 0.0
                p = fields.get((comp + "Phase", e + 1))
                ph = np.zeros_like(mag) if p is None else np.deg2rad(_floats(p).reshape(el.size, az.size))
                tgt[e] = mag * np.exp(1j * ph)
        out.append(PatternArray(ft, fp, el, az, positions=pos, coupling=C, fc=fc,
                                name=kids.get("name", "qdant")))
    return out, layout
