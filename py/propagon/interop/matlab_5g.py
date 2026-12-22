"""Propagon channels in MATLAB's 5G Toolbox (3.3).

Two ways, both through one MAT-file (version 7.3) and small MATLAB functions
that :func:`~propagon.interop.matlab_rays.matlab_tools` copies:

* **The channel itself.** :func:`save_matlab_channel` writes path gains, path delays and
  sample times with the shapes the toolbox uses. ``propagon_apply_channel.m`` passes a
  waveform through them and ``propagon_channel_grid.m`` gives the channel of every
  subcarrier and symbol, sized like a perfect channel estimate.
* **A delay profile.** :func:`cdl_profile` and :func:`tdl_profile` turn ray-traced paths,
  a simulated channel or a TR 38.901 profile into the properties of ``nrCDLChannel`` and
  ``nrTDLChannel`` with ``DelayProfile = 'Custom'``. ``propagon_nr_channel.m`` creates
  the object. The toolbox then draws its own random phases, so only the statistics are
  Propagon's.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import zenith_azimuth
from .mat73 import save_mat73

FORMAT = "propagon-matlab-channel-1"


def _profile_rows(source, rx_index):
    """delay (s), linear power, angles (deg) and the line-of-sight row."""
    from ..raytrace import KIND_LOS, Paths
    if isinstance(source, Paths):
        v = source.valid[rx_index] & (source.path_gain()[rx_index] > 0)
        zd, ad = np.rad2deg(zenith_azimuth(source.dod[rx_index, v]))
        za, aa = np.rad2deg(zenith_azimuth(source.doa[rx_index, v]))
        co = np.sum(np.abs(source.a[rx_index, v][:, [0, 1], [0, 1]]) ** 2, 1)
        cross = np.sum(np.abs(source.a[rx_index, v][:, [0, 1], [1, 0]]) ** 2, 1)
        return dict(delay=source.delay[rx_index, v], power=source.path_gain()[rx_index, v], aod=ad, zod=zd, aoa=aa,
                    zoa=za, los=source.kind[rx_index, v] == KIND_LOS, xpr=(co, cross))
    if hasattr(source, "delays_s"):                      # propagon.cdl.CDL or TDL
        d = dict(delay=np.asarray(source.delays_s), power=np.asarray(source.powers), los=np.asarray(source.los))
        if hasattr(source, "aod"):
            d.update({k: np.asarray(getattr(source, k)) for k in ("aod", "zod", "aoa", "zoa")},
                     spreads=[source.c_asd, source.c_asa, source.c_zsd, source.c_zsa], xpr_db=source.xpr_db)
        return d
    if hasattr(source, "coeff"):                         # propagon.Channel: powers over the antennas
        p = np.mean(np.abs(source.coeff) ** 2, axis=(0, 1, 2))
        los = np.zeros(len(p), bool)
        if source.los and len(p):
            los[int(np.argmin(source.delays[0]))] = True
        d = dict(delay=np.asarray(source.delays[0]), power=p, los=los)
        info = source.path_info or {}
        if all(k in info and np.shape(info[k]) == p.shape for k in ("aod", "zod", "aoa", "zoa")):
            d.update({k: np.asarray(info[k], float) for k in ("aod", "zod", "aoa", "zoa")})
        keep = p > 0
        return {k: v[keep] for k, v in d.items()}
    raise TypeError(f"no delay profile in a {type(source).__name__}")


def _merge_los(d):
    """Line of sight first and joined with the scattered cluster of the same
    delay, if there is one: the toolbox splits the first cluster by its K-factor."""
    if not len(d["delay"]):
        raise ValueError("the link has no paths")
    order = np.argsort(~d["los"], kind="stable")         # otherwise the order of the source, as in TR 38.901
    d = {k: v[order] if isinstance(v, np.ndarray) and len(v) == len(order) else v for k, v in d.items()}
    if "xpr" in d:
        d["xpr"] = tuple(x[order] for x in d["xpr"])
    k_db = -np.inf
    if d["los"].any():
        same = np.nonzero(~d["los"] & (np.abs(d["delay"] - d["delay"][0]) < 1e-12))[0]
        k_db = np.inf
        if len(same):
            j = same[0]
            k_db = 10 * np.log10(d["power"][0] / d["power"][j])
            d["power"] = d["power"].copy()
            d["power"][0] += d["power"][j]
            keep = np.arange(len(order)) != j
            d = {k: v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v for k, v in d.items()}
    d["delay"] = d["delay"] - d["delay"].min()
    return d, k_db


def tdl_profile(source, rx_index: int = 0, fc: float | None = None, max_doppler: float = 0.0, k_factor_db: float = 100.0) -> dict:
    """Properties of ``nrTDLChannel`` for a custom profile.

    ``source``: :class:`~propagon.Paths` (receiver ``rx_index``), a
    :class:`~propagon.Channel`, or a :class:`propagon.cdl.TDL` or
    :class:`~propagon.cdl.CDL`. Gains are relative to the total power. A line-of-sight path
    becomes a Rician first tap; ``k_factor_db`` is its K-factor when the source
    has no scattered power at that delay."""
    d, k_db = _merge_los(_profile_rows(source, rx_index))
    los = np.isfinite(k_db) or k_db > 0
    return dict(DelayProfile="Custom", PathDelays=d["delay"], AveragePathGains=10 * np.log10(d["power"] / d["power"].sum()),
                FadingDistribution="Rician" if los else "Rayleigh",
                KFactorFirstTap=float(k_factor_db if np.isposinf(k_db) else k_db) if los else 0.0,
                MaximumDopplerShift=float(max_doppler))


def cdl_profile(source, rx_index: int = 0, fc: float | None = None, max_doppler: float = 0.0, k_factor_db: float = 100.0,
                angle_spreads=None, xpr_db: float | None = None) -> dict:
    """Properties of ``nrCDLChannel`` for a custom profile.

    Every path becomes a cluster with its delay, power and angles (degrees, in
    the global axes of TR 38.901). ``angle_spreads``: the cluster-wise spreads
    ``[C_ASD, C_ASA, C_ZSD, C_ZSA]``, zero for traced paths by default and those of the model
    for a :class:`~propagon.cdl.CDL`. ``xpr_db``: from the field
    matrices of traced paths (power-weighted, at most 60 dB) if not given.
    ``fc`` is needed for sources without a carrier. See also :func:`tdl_profile`."""
    d, k_db = _merge_los(_profile_rows(source, rx_index))
    if "aod" not in d:
        raise ValueError("this source has no path angles: use tdl_profile")
    los = np.isfinite(k_db) or k_db > 0
    fc = fc or getattr(source, "fc", None)
    if fc is None:
        raise ValueError("give the carrier frequency fc")
    if xpr_db is None:
        xpr_db = d.get("xpr_db")
        if xpr_db is None and "xpr" in d:
            co, cross = d["xpr"][0].sum(), d["xpr"][1].sum()
            xpr_db = min(10 * np.log10(co / cross), 60.0) if cross > 0 else 60.0
        xpr_db = 60.0 if xpr_db is None else xpr_db
    wrap = lambda x: (np.asarray(x) + 180) % 360 - 180   # noqa: E731
    return dict(DelayProfile="Custom", PathDelays=d["delay"], AveragePathGains=10 * np.log10(d["power"] / d["power"].sum()),
                AnglesAoD=wrap(d["aod"]), AnglesAoA=wrap(d["aoa"]), AnglesZoD=d["zod"], AnglesZoA=d["zoa"],
                HasLOSCluster=bool(los), KFactorFirstCluster=float(k_factor_db if np.isposinf(k_db) else k_db) if los else 0.0,
                AngleSpreads=np.asarray(angle_spreads if angle_spreads is not None else d.get("spreads", [0.0] * 4), float),
                XPR=float(xpr_db), NumStrongestClusters=0.0, CarrierFrequency=float(fc),
                MaximumDopplerShift=float(max_doppler))


def save_matlab_channel(filename, channel, cdl: dict | None = None, tdl: dict | None = None, excess_delay: bool = True) -> Path:
    """Write a :class:`~propagon.Channel` for the 5G Toolbox to a version 7.3 MAT-file.

    Variables: ``pathGains`` (snapshots by paths by transmit by receive antennas,
    as ``nrCDLChannel`` returns them), ``pathDelays`` (snapshots by paths, s),
    ``sampleTimes`` (s), ``carrierFrequency``, ``pathLoss`` (dB, first snapshot), positions,
    and the structs ``cdl`` and ``tdl`` from :func:`cdl_profile` and
    :func:`tdl_profile` if given (``cdl`` or ``tdl`` alone also works with
    ``channel=None``)."""
    out = dict(format=FORMAT)
    if channel is not None:
        tau = np.asarray(channel.delays, float)
        if excess_delay:
            tau = tau - tau.min()
        times = np.broadcast_to(np.asarray(channel.times, float).ravel(), (channel.coeff.shape[0],))
        out.update(pathGains=np.transpose(channel.coeff, (0, 3, 2, 1)), pathDelays=tau, sampleTimes=times[:, None],
                   carrierFrequency=float(channel.fc), pathLoss=float(np.ravel(channel.loss_db)[0]),
                   txPosition=np.ravel(channel.tx_position)[:3][:, None],
                   rxPositions=np.atleast_2d(channel.rx_positions)[:, :3].T)
    elif cdl is None and tdl is None:
        raise ValueError("nothing to write")
    for k, v in (("cdl", cdl), ("tdl", tdl)):
        if v is not None:
            out[k] = v
    return Path(save_mat73(filename, out))
