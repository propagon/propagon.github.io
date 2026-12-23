"""The weak level where the ray tracer finds nothing (6.0).

A few reflections and diffractions do not reach every corner of a city, and a
phone there still hears the cell, from what many small things scatter.
:class:`Diffuse` is that background: the path loss of TR 38.901 for street
canyons without line of sight, some dB weaker, and the gain that the antenna
has over the directions in which this energy leaves: around the azimuth of the
phone with the scenario's azimuth spread, and higher than the straight line by
its zenith offset. So a cell that is turned away gets weaker there, too.
"""
from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from ..scenarios import get_scenario

__all__ = ["Diffuse"]

_AZ, _ZE = 6.0, 2.0                      # steps of the tables, degrees


class Diffuse:
    """The background of a carrier ``fc`` (Hz), ``below_db`` under the path
    loss of TR 38.901 UMi without line of sight."""

    def __init__(self, fc: float, below_db: float = 10.0):
        self.fc, self.below_db = float(fc), float(below_db)
        self.scenario = get_scenario("UMi")

        def nlos(d):
            return self.scenario.params("NLOS", self.fc / 1e9, d, 1.5, 10.0)
        self.azimuth_spread = float(10 ** nlos(100.0).mu["ASD"])
        self._far = np.geomspace(10.0, 5000.0, 40)
        self._higher = np.array([-nlos(d).zod_offset for d in self._far])
        self._tables = {}

    def path_gain_db(self, mast, points) -> np.ndarray:
        """Path gain between isotropic antennas, dB ``(N,)``."""
        d2 = np.maximum(np.hypot(*(points[:, :2] - mast[:2]).T), 10.0)
        d3 = np.hypot(d2, points[:, 2] - mast[2])
        pl, _ = self.scenario.pathloss(d2, d3, max(mast[2], 3.0), np.maximum(points[:, 2], 1.5), self.fc / 1e9,
                                       np.zeros(len(points), bool))
        return -np.asarray(pl, float) - self.below_db

    def _table(self, cell) -> np.ndarray:
        """Gain of the cell's antenna averaged over the azimuth spread, by
        azimuth from the boresight and zenith angle. The zenith spread (about
        one degree) is less than a step of the table."""
        a = cell.antenna
        key = (*(getattr(a, f.name) for f in fields(a) if f.name != "_custom_gain"), id(a._custom_gain), cell.downtilt_deg)
        if key not in self._tables:
            if len(self._tables) > 500:
                self._tables.clear()
            az = np.arange(0, 360, _AZ)
            p, t = np.meshgrid(np.deg2rad(az), np.deg2rad(np.arange(0, 180 + _ZE, _ZE)), indexing="ij")
            d = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
            w = np.exp(-0.5 * (((az[:, None] - az + 180) % 360 - 180) / self.azimuth_spread) ** 2)
            self._tables[key] = (w / w.sum(1, keepdims=True)) @ 10 ** (replace(cell, azimuth_deg=0.0).antenna_gain_db(d, self.fc) / 10)
        return self._tables[key]

    def antenna_gain(self, cell, points) -> np.ndarray:
        """Gain (linear) of the cell's antenna for the background at ``points`` ``(N, 3)``."""
        if cell.antenna is None:
            return np.ones(len(points))
        T, v = self._table(cell), points - cell.position
        d2 = np.hypot(v[:, 0], v[:, 1])
        az = (np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) - cell.azimuth_deg) % 360 / _AZ
        ze = np.clip(np.rad2deg(np.arctan2(d2, v[:, 2])) - np.interp(d2, self._far, self._higher), 0, 180) / _ZE
        i, j = np.minimum(az.astype(int), T.shape[0] - 1), np.minimum(ze.astype(int), T.shape[1] - 2)
        u, w, k = az - i, ze - j, (i + 1) % T.shape[0]
        return (1 - u) * ((1 - w) * T[i, j] + w * T[i, j + 1]) + u * ((1 - w) * T[k, j] + w * T[k, j + 1])
