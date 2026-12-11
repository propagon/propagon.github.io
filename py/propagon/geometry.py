"""Coordinate conventions and rotations.

Propagon uses the global coordinate system (GCS) of 3GPP TR 38.901 Sec. 7.1:
x/y span the ground plane, z points up. Directions are given as
zenith angle ``theta`` (0 = up, 90 deg = horizon) and azimuth ``phi``
(counter-clockwise from +x). All public angles are in degrees; internal maths
works in radians.
"""
from __future__ import annotations

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0


def wavelength(fc: float) -> float:
    """Free-space wavelength in metres for carrier frequency ``fc`` in Hz."""
    return SPEED_OF_LIGHT / fc


def unit_vector(theta, phi):
    """Unit direction vector(s) for zenith ``theta`` and azimuth ``phi`` (radians).

    Returns an array of shape ``(..., 3)``.
    """
    theta, phi = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(phi, dtype=float))
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], axis=-1)


def theta_hat(theta, phi):
    """Spherical unit vector in the direction of increasing zenith angle."""
    theta, phi = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(phi, dtype=float))
    ct = np.cos(theta)
    return np.stack([ct * np.cos(phi), ct * np.sin(phi), -np.sin(theta)], axis=-1)


def phi_hat(phi):
    """Spherical unit vector in the direction of increasing azimuth."""
    phi = np.asarray(phi, dtype=float)
    return np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)


def angles_of(v):
    """Zenith and azimuth angles (radians) of vectors ``v`` with shape ``(..., 3)``."""
    v = np.asarray(v, dtype=float)
    r = np.linalg.norm(v, axis=-1)
    r = np.where(r == 0, 1.0, r)
    theta = np.arccos(np.clip(v[..., 2] / r, -1.0, 1.0))
    phi = np.arctan2(v[..., 1], v[..., 0])
    return theta, phi


def rotation_matrix(bearing=0.0, downtilt=0.0, slant=0.0):
    """Rotation from local (antenna) to global coordinates, TR 38.901 eq. (7.1-1).

    ``bearing`` (alpha) rotates about z, ``downtilt`` (beta) about the rotated y
    axis (positive values tilt the boresight towards the ground) and ``slant``
    (gamma) about the rotated x axis. Angles in degrees. Accepts scalars or
    arrays of equal shape and returns ``(..., 3, 3)``.
    """
    a, b, g = (np.deg2rad(np.asarray(x, dtype=float)) for x in (bearing, downtilt, slant))
    a, b, g = np.broadcast_arrays(a, b, g)
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    R = np.empty(a.shape + (3, 3))
    R[..., 0, 0] = ca * cb
    R[..., 0, 1] = ca * sb * sg - sa * cg
    R[..., 0, 2] = ca * sb * cg + sa * sg
    R[..., 1, 0] = sa * cb
    R[..., 1, 1] = sa * sb * sg + ca * cg
    R[..., 1, 2] = sa * sb * cg - ca * sg
    R[..., 2, 0] = -sb
    R[..., 2, 1] = cb * sg
    R[..., 2, 2] = cb * cg
    return R


def wrap_deg(x):
    """Wrap angles in degrees to the interval [-180, 180)."""
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def fold_zenith_deg(theta):
    """Map zenith angles in degrees back into [0, 180] (TR 38.901 step 7)."""
    t = np.mod(theta, 360.0)
    return np.where(t > 180.0, 360.0 - t, t)
