"""Sionna RT: computed paths in and out (3.2).

Scenes go through :func:`propagon.load_scene` and :func:`propagon.save_scene`
(Mitsuba XML, 2.9). This module adds the paths.

In the Python environment that runs Sionna RT::

    tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")   # same for rx
    paths = PathSolver()(scene, max_depth=3)
    propagon.interop.save_sionna(paths, "paths.npz")

Then anywhere (Sionna is not needed)::

    sc = propagon.interop.load_sionna("paths.npz", scene="scene.xml")
    sc.paths("tx", "rx", sc.carriers[0])     # propagon.Paths

:func:`load_sionna` also takes the live ``Paths`` object. With one isotropic
antenna of two polarizations (``"VH"`` or ``"cross"``) at both ends the full 2x2
field matrix of every path is recovered; with ``"V"`` only its vertical entry is
known (see :func:`~propagon.interop.base.single_polarization`). Devices must
have zero roll and pitch, so that their polarization axes are the global ones.

:func:`to_sionna` returns stored paths as arrays with the names, shapes, units
and interaction codes of Sionna's own ``Paths``.
"""
from __future__ import annotations

import os

import numpy as np

from ..raytrace import INTER_DIFFRACTION, INTER_REFLECTION, INTER_SCATTERING
from .base import (INTER_TRANSMISSION, build_paths, make_scenario, single_polarization, split_transmissions,
                   unit_from_zenith_azimuth, warn, zenith_azimuth)

# Sionna RT InteractionType values
_FROM_SIONNA = {0: 0, 1: INTER_REFLECTION, 2: INTER_SCATTERING, 4: INTER_TRANSMISSION, 8: INTER_DIFFRACTION}
_TO_SIONNA = {0: 0, INTER_REFLECTION: 1, INTER_SCATTERING: 2, INTER_DIFFRACTION: 8}


def _np(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def _positions(p):
    p = _np(p)
    return p.T if p.ndim == 2 and p.shape[0] == 3 else p.reshape(-1, 3)


def _jones(array, what):
    """(theta, phi) response of every polarization of a one-element isotropic array."""
    if int(array.array_size) != 1:
        raise ValueError(f"the {what} array has {int(array.array_size)} elements: trace with a one-element array "
                         "(PlanarArray(num_rows=1, num_cols=1, ...)); Propagon applies any array afterwards")
    import mitsuba as mi
    theta, phi = np.array([0.4, 1.2, 1.57, 2.5]), np.array([0.0, 1.0, -2.0, 3.0])
    out = []
    for pat in array.antenna_pattern.patterns:
        c = [_np(x.real) + 1j * _np(x.imag) for x in pat(mi.Float(theta), mi.Float(phi))]
        c = np.stack([np.broadcast_to(v, 4) for v in c])
        if np.abs(c - c[:, :1]).max() > 1e-5:
            raise ValueError(f'the {what} antenna is not isotropic: trace with pattern="iso"; Propagon applies any '
                             "antenna afterwards")
        out.append(c[:, 0])
    return np.array(out)


def sionna_arrays(paths) -> dict:
    """NumPy arrays of a Sionna RT ``Paths`` object, as :func:`save_sionna`
    writes them: ``a (rx, rx pol, tx, tx pol, path)``, all others
    ``(rx, tx, path)`` or ``(depth, rx, tx, path[, 3])``."""
    re, im = paths.a
    one = (lambda x: _np(x)) if paths.synthetic_array else (lambda x: _np(x)[:, 0, :, 0])
    deep = (lambda x: _np(x)) if paths.synthetic_array else (lambda x: _np(x)[:, :, 0, :, 0])
    out = dict(a=_np(re) + 1j * _np(im), tau=one(paths.tau), valid=one(paths.valid).astype(bool),
               theta_t=one(paths.theta_t), phi_t=one(paths.phi_t), theta_r=one(paths.theta_r),
               phi_r=one(paths.phi_r), doppler=one(paths.doppler),
               tx=_positions(paths.sources), rx=_positions(paths.targets),
               fc=np.array(float(_np(paths._frequency).ravel()[0])),
               jones_tx=_jones(paths.tx_array, "transmit"), jones_rx=_jones(paths.rx_array, "receive"))
    if out["tau"].shape[-1]:
        out["interactions"] = deep(paths.interactions).astype(np.int64)
        out["vertices"] = deep(paths.vertices)
    return out


def save_sionna(paths, filename) -> str:
    """Write a Sionna RT ``Paths`` object to a ``.npz`` file that
    :func:`load_sionna` reads without Sionna."""
    filename = os.fspath(filename)
    if not filename.endswith(".npz"):
        filename += ".npz"
    np.savez_compressed(filename, format="propagon-sionna-paths-1", **sionna_arrays(paths))
    return filename


def load_sionna(source, scene=None, name: str = "sionna", tx_set: str = "tx", rx_set: str = "rx"):
    """Paths computed by Sionna RT as a scenario.

    ``source``: a file from :func:`save_sionna`, the arrays of
    :func:`sionna_arrays` or :func:`to_sionna`, or a live Sionna ``Paths``
    object. ``scene``: the scene the paths belong to (a
    :class:`~propagon.scene.Scene` or a Mitsuba XML file), stored with them and
    needed to trace again."""
    if isinstance(source, (str, os.PathLike)):
        with np.load(source, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
    elif isinstance(source, dict):
        d = dict(source)
    else:
        d = sionna_arrays(source)
    if isinstance(scene, (str, os.PathLike)):
        from ..sceneio import load_scene
        scene = load_scene(scene)
    fc = float(d["fc"])
    tx, rx = np.asarray(d["tx"], float), np.asarray(d["rx"], float)
    A = np.asarray(d["a"], complex)
    Jt, Jr = np.asarray(d["jones_tx"], complex), np.asarray(d["jones_rx"], complex)
    full = Jt.shape == (2, 2) and Jr.shape == (2, 2)
    if not full and not (np.allclose(np.abs(Jt), [[1, 0]]) and np.allclose(np.abs(Jr), [[1, 0]])):
        raise ValueError('use polarization="V", "VH" or "cross" at both ends')
    if full:                                             # measured = Jr A Jt^T
        A = np.einsum("ij,rjtkp,lk->ritlp", np.linalg.inv(Jr), A, np.linalg.inv(Jt))
    else:
        warn('the Sionna paths were traced with one polarization ("V"): only the vertical entry of the field '
             'matrices is known. Trace with polarization="VH" for all four.')
    plist = []
    for t in range(len(tx)):
        r, p = np.nonzero(np.asarray(d["valid"])[:, t])
        field = A[r, :, t, :, p] if full else single_polarization(A[r, 0, t, 0, p])
        if "interactions" in d and len(r):
            raw = np.asarray(d["interactions"])[:, r, t, p].T
            codes = np.zeros(raw.shape, int)
            for k, v in _FROM_SIONNA.items():
                codes[raw == k] = v
            pts, codes, ntr = split_transmissions(np.moveaxis(np.asarray(d["vertices"])[:, r, t, p], 0, 1), codes)
        else:
            pts, codes, ntr = np.zeros((len(r), 1, 3)) * np.nan, np.zeros((len(r), 1), int), np.zeros(len(r), int)

        def g(k, r=r, t=t, p=p):
            return np.asarray(d[k], float)[r, t, p]
        plist.append(build_paths(tx[t], rx, fc, r, field, g("tau"), unit_from_zenith_azimuth(g("theta_t"), g("phi_t")),
                                 unit_from_zenith_azimuth(g("theta_r"), g("phi_r")), pts, codes, ntr, g("doppler")))
    return make_scenario(name, scene, [(tx_set, rx_set, fc, plist)], {tx_set: tx}, {rx_set: rx}, "Sionna RT",
                         report=dict(polarization="full" if full else "vertical only"))


def to_sionna(source, tx_set: str | None = None, rx_set: str | None = None, fc: float | None = None) -> dict:
    """Paths as arrays laid out like the attributes of Sionna RT's ``Paths``
    for one isotropic antenna with polarization ``"VH"`` at both ends and
    ``synthetic_array=True``.

    ``source``: a scenario, a :class:`~propagon.Paths` or a list of them (one per
    transmitter). Returns ``a (num_rx, 2, num_tx, 2, num_paths)`` without the
    carrier phase, ``tau`` (-1 where there is no path), ``theta_t``, ``phi_t``,
    ``theta_r``, ``phi_r``, ``doppler``, ``valid`` ``(num_rx, num_tx,
    num_paths)``, ``interactions (depth, num_rx, num_tx, num_paths)`` with
    Sionna's codes and ``vertices``. Walls a path passes through are not listed
    among the interactions, because Propagon keeps only their number."""
    from ..raytrace import Paths
    if isinstance(source, Paths):
        plist = [source]
    elif isinstance(source, (list, tuple)):
        plist = list(source)
    else:
        links = [l for l in source.links if (fc is None or abs(l["fc"] - fc) <= 1e-6 * fc)
                 and tx_set in (None, l["tx_set"]) and rx_set in (None, l["rx_set"])]
        if len(links) != 1:
            raise ValueError(f"{len(links)} stored links match: give tx_set, rx_set and fc")
        l = links[0]
        plist = [source.paths(l["tx_set"], l["rx_set"], l["fc"], j) for j in range(len(source.device_set(l["tx_set"])))]
    N, T = plist[0].n_rx, len(plist)
    P = max(p.valid.shape[1] for p in plist)
    D = max(max(p.points.shape[2] for p in plist), 1)
    out = dict(a=np.zeros((N, 2, T, 2, P), complex), tau=np.full((N, T, P), -1.0), valid=np.zeros((N, T, P), bool))
    out.update({k: np.zeros((N, T, P)) for k in ("theta_t", "phi_t", "theta_r", "phi_r", "doppler")})
    out["interactions"] = np.zeros((D, N, T, P), np.int64)
    out["vertices"] = np.zeros((D, N, T, P, 3))
    for t, p in enumerate(plist):
        r, s = np.nonzero(p.valid)
        out["a"][r, :, t, :, s] = p.a[r, s]
        out["tau"][r, t, s] = p.delay[r, s]
        out["valid"][r, t, s] = True
        out["theta_t"][r, t, s], out["phi_t"][r, t, s] = zenith_azimuth(p.dod[r, s])
        out["theta_r"][r, t, s], out["phi_r"][r, t, s] = zenith_azimuth(p.doa[r, s])
        if p.doppler is not None:
            out["doppler"][r, t, s] = p.doppler[r, s]
        if p.interactions is not None:
            for d in range(p.points.shape[2]):
                c = p.interactions[r, s, d]
                out["interactions"][d, r, t, s] = np.select([c == k for k in _TO_SIONNA], list(_TO_SIONNA.values()), 0)
                out["vertices"][d, r, t, s] = np.where(c[:, None] != 0, p.points[r, s, d], 0.0)
    out.update(tx=np.array([p.tx for p in plist]), rx=plist[0].rx.copy(), fc=np.array(plist[0].fc),
               jones_tx=np.eye(2, dtype=complex), jones_rx=np.eye(2, dtype=complex))
    return out
