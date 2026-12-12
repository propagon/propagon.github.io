"""Reconfigurable intelligent surfaces (RIS).

A RIS is a planar array of passive unit cells that re-radiate the incident wave
with a programmable phase (and amplitude). Propagon computes the cascaded
channel TX -> cell -> RX element by element with exact spherical distances, so
the same model covers the near field (large surfaces, short links) and the far
field. Each unit cell follows the path-loss model of Tang et al., "Wireless
communications with reconfigurable intelligent surface: path loss modeling and
experimental measurement", IEEE Trans. Wireless Commun., 20(1), 2021:

    h_m = sqrt(G d_x d_y lambda^2 / (64 pi^3)) * sqrt(F(th_t,m) F(th_r,m))
          * Gamma_m * e^{-j k (r_t,m + r_r,m)} / (r_t,m r_r,m)

times the TX and RX antenna fields towards cell m. ``F`` is the normalised
power pattern of a cell, cos^q of the angle from the surface normal, and ``G``
its gain. By default ``G`` is the aperture gain 4 pi d_x d_y / lambda^2 and
``q = G/2 - 1``, which makes the pattern integrate to the gain.

The TX-RIS and RIS-RX links are line-of-sight, which is how RISs are deployed.
The polarisation is assumed to be kept by the surface (co-polar reflection).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import SPEED_OF_LIGHT, rotation_matrix, wavelength


@dataclass
class RIS:
    """A planar RIS.

    Parameters
    ----------
    position: centre of the surface (x, y, z) in metres.
    rows, cols: number of unit cells along the surface's vertical and
        horizontal axes.
    fc: design frequency in Hz; sets the default cell spacing (half a wavelength).
    orientation: ``(bearing, downtilt, slant)`` in degrees. The surface normal
        is the local x axis (bearing 0 faces +x), cells lie in the local y-z plane.
    dx, dy: cell spacing in metres along the horizontal and vertical axes.
    amplitude: reflection amplitude |Gamma| of every cell (0..1).
    gain_db: unit-cell gain; default is the aperture gain.
    """

    position: np.ndarray
    rows: int = 16
    cols: int = 16
    fc: float = 28e9
    orientation: tuple = (0.0, 0.0, 0.0)
    dx: float | None = None
    dy: float | None = None
    amplitude: float = 0.9
    gain_db: float | None = None
    phase: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float)
        lam = wavelength(self.fc)
        self.dx = lam / 2 if self.dx is None else float(self.dx)
        self.dy = lam / 2 if self.dy is None else float(self.dy)
        if self.phase is None:
            self.phase = np.zeros(self.n_cells)

    # ---- geometry --------------------------------------------------------
    @property
    def n_cells(self) -> int:
        return self.rows * self.cols

    @property
    def size(self):
        """Width and height in metres."""
        return self.cols * self.dx, self.rows * self.dy

    @property
    def rotation(self):
        return rotation_matrix(*self.orientation)

    @property
    def normal(self):
        return self.rotation[:, 0]

    def cell_positions(self) -> np.ndarray:
        """Global positions of the cells, shape ``(n_cells, 3)``, row-major."""
        y = (np.arange(self.cols) - (self.cols - 1) / 2) * self.dx
        z = (np.arange(self.rows) - (self.rows - 1) / 2) * self.dy
        Z, Y = np.meshgrid(z, y, indexing="ij")
        local = np.stack([np.zeros(Z.size), Y.ravel(), Z.ravel()], 1)
        return self.position + local @ self.rotation.T

    @property
    def cell_gain(self) -> float:
        if self.gain_db is not None:
            return 10 ** (self.gain_db / 10)
        return 4 * np.pi * self.dx * self.dy / wavelength(self.fc) ** 2

    @property
    def q(self) -> float:
        return max(self.cell_gain / 2 - 1, 0.0)

    def pattern(self, cos_angle):
        """Normalised power pattern ``F`` of one cell (zero behind the surface)."""
        c = np.clip(cos_angle, 0.0, 1.0)
        return c ** self.q

    # ---- phase profiles --------------------------------------------------
    def focus(self, tx_position, rx_position, bits: int | None = None):
        """Set phases that add all cells in phase at ``rx_position``.

        Works in the near and the far field. ``bits`` quantises the phases
        (e.g. 1 for a binary surface).
        """
        p = self.cell_positions()
        k = 2 * np.pi / wavelength(self.fc)
        d = (np.linalg.norm(p - np.asarray(tx_position, float), axis=1)
             + np.linalg.norm(p - np.asarray(rx_position, float), axis=1))
        self.phase = self._quantise(np.mod(k * d, 2 * np.pi), bits)
        return self

    def steer(self, incident, reflected, bits: int | None = None):
        """Far-field profile: plane wave arriving from direction ``incident``
        (unit vector pointing from the surface towards the source) is sent
        towards ``reflected`` (unit vector away from the surface)."""
        p = self.cell_positions() - self.position
        k = 2 * np.pi / wavelength(self.fc)
        u_i = np.asarray(incident, float) / np.linalg.norm(incident)
        u_r = np.asarray(reflected, float) / np.linalg.norm(reflected)
        self.phase = self._quantise(np.mod(-k * p @ (u_i + u_r), 2 * np.pi), bits)
        return self

    def specular(self):
        """All cells at the same phase: the surface behaves like a mirror."""
        self.phase = np.zeros(self.n_cells)
        return self

    @staticmethod
    def _quantise(ph, bits):
        if bits is None:
            return ph
        step = 2 * np.pi / 2 ** int(bits)
        return np.mod(np.round(ph / step) * step, 2 * np.pi)

    # ---- channel ---------------------------------------------------------
    def cascade(self, tx_pos, rx_pos, fc: float, tx_field=None, rx_field=None):
        """Narrowband cascaded gain TX -> RIS -> RX.

        ``tx_pos``/``rx_pos`` have shape ``(T, 3)``. ``tx_field(u)`` and
        ``rx_field(u)`` return the complex co-polar antenna field for unit
        vectors ``u`` of shape ``(T, M, 3)`` (pointing away from the
        antenna) with a trailing port axis; omit them for isotropic antennas.
        Returns per-cell terms ``(T, M[, U, S])`` and path lengths ``(T, M)``.
        """
        lam = wavelength(fc)
        k = 2 * np.pi / lam
        p = self.cell_positions()                                  # (M, 3)
        vt = p[None] - np.asarray(tx_pos, float)[:, None]          # (T, M, 3) tx -> cell
        vr = np.asarray(rx_pos, float)[:, None] - p[None]          # cell -> rx
        rt, rr = np.linalg.norm(vt, axis=-1), np.linalg.norm(vr, axis=-1)
        ut, ur = vt / rt[..., None], vr / rr[..., None]
        n = self.normal
        F = self.pattern(-ut @ n) * self.pattern(ur @ n)           # (T, M)
        amp = np.sqrt(self.cell_gain * self.dx * self.dy * lam ** 2 / (64 * np.pi ** 3))
        g = (amp * np.sqrt(F) * self.amplitude * np.exp(1j * self.phase)[None]
             * np.exp(-1j * k * (rt + rr)) / (rt * rr))
        if tx_field is not None or rx_field is not None:
            ft = tx_field(ut) if tx_field is not None else np.ones(ut.shape[:2] + (1,))
            fr = rx_field(-ur) if rx_field is not None else np.ones(ur.shape[:2] + (1,))
            g = g[..., None, None] * fr[..., :, None] * ft[..., None, :]
        return g, rt + rr


def ris_power_far_field(ris: RIS, d_tx: float, d_rx: float, cos_t=1.0, cos_r=1.0,
                        g_tx=1.0, g_rx=1.0) -> float:
    """Closed-form far-field beamforming gain (power ratio) of Tang et al., eq. (7)."""
    lam = wavelength(ris.fc)
    return (g_tx * g_rx * ris.cell_gain * ris.n_cells ** 2 * ris.dx * ris.dy * lam ** 2
            * ris.pattern(cos_t) * ris.pattern(cos_r) * ris.amplitude ** 2
            / (64 * np.pi ** 3 * d_tx ** 2 * d_rx ** 2))


__all__ = ["RIS", "ris_power_far_field", "SPEED_OF_LIGHT"]
