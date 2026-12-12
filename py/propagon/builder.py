"""Channel-building tools beyond the stochastic model.

* :func:`add_paths` combines the paths of several channels of the same link
  (e.g. two scenarios, or stochastic clusters plus deterministic ones).
* :func:`scatterer_channel` builds a channel from given scatterer positions
  (semi-deterministic clusters, single or double bounce), with drifting.
* :func:`channel_lsps` recomputes the large-scale parameters (DS, angle spreads,
  K-factor, power) from a channel's paths.
* :func:`lsp_map` evaluates the spatially consistent large-scale parameters of a
  simulation on a grid.
"""
from __future__ import annotations

import numpy as np

from .geometry import SPEED_OF_LIGHT, angles_of, rotation_matrix, wavelength
from .metrics import circular_angle_spread, rms_delay_spread

__all__ = ["add_paths", "scatterer_channel", "channel_lsps", "lsp_map"]


def add_paths(*channels, weights=None):
    """Combine the paths of channels of the same link into one channel.

    All channels need the same snapshots and antenna ports. ``weights`` scales
    the power of each channel (linear, default 1). The result keeps the first
    channel's metadata; its ``loss_db`` is the combined power and its ``lsp``
    are recomputed from the paths (:func:`channel_lsps`).
    """
    from .simulation import Channel
    if not channels:
        raise ValueError("give at least one channel")
    base = channels[0]
    w = np.ones(len(channels)) if weights is None else np.asarray(weights, dtype=float)
    if w.size != len(channels):
        raise ValueError("one weight per channel")
    for c in channels[1:]:
        if c.coeff.shape[:3] != base.coeff.shape[:3]:
            raise ValueError("channels must share snapshots and antenna ports")
    coeff = np.concatenate([np.sqrt(wi) * c.coeff for wi, c in zip(w, channels)], axis=-1)
    delays = np.concatenate([c.delays for c in channels], axis=-1)
    info = {}
    for key in ("power", "aoa", "aod", "zoa", "zod"):
        if all(key in c.path_info for c in channels):
            vals = [np.asarray(c.path_info[key], dtype=float) * (wi if key == "power" else 1.0)
                    for wi, c in zip(w, channels)]
            info[key] = np.concatenate(vals)
    lin = sum(wi * 10 ** (-np.asarray(c.loss_db, dtype=float) / 10) for wi, c in zip(w, channels))
    out = Channel(coeff=coeff, delays=delays, fc=base.fc, times=base.times,
                  rx_positions=base.rx_positions, tx_position=base.tx_position,
                  state=base.state, los=any(c.los for c in channels),
                  loss_db=-10 * np.log10(np.maximum(lin, 1e-300)), lsp=dict(base.lsp),
                  path_info=info, clusters=None)
    out.lsp.update(channel_lsps(out))
    return out


def channel_lsps(ch, snapshot: int = 0) -> dict:
    """Large-scale parameters of a channel from its paths at one snapshot:
    ``DS`` [s], ``ASA``/``ASD``/``ZSA``/``ZSD`` [deg] (when the channel has path
    angles), ``K`` [dB] (power of the strongest path over the rest, LOS links)
    and ``P`` (total path power, dB)."""
    p = np.sum(np.abs(ch.coeff[snapshot]) ** 2, axis=(0, 1))
    tot = p.sum()
    out = {"P": float(10 * np.log10(max(tot, 1e-300))),
           "DS": float(rms_delay_spread(ch.delays[snapshot], p))}
    info = ch.path_info or {}
    if "power" in info and len(info["power"]) == p.size:
        pa = np.asarray(info["power"], dtype=float)
        for k, name in (("aoa", "ASA"), ("aod", "ASD"), ("zoa", "ZSA"), ("zod", "ZSD")):
            if k in info:
                out[name] = float(circular_angle_spread(np.asarray(info[k], dtype=float), pa))
    if ch.los and p.size > 1:
        i = int(np.argmin(ch.delays[snapshot]))
        out["K"] = float(10 * np.log10(p[i] / max(tot - p[i], 1e-300)))
    return out


def scatterer_channel(sim, tx, rx, scatterers, powers=None, first_bounce=None,
                      include_los: bool = True, k_factor_db: float | None = None,
                      xpr_db: float | None = None, seed: int | None = None):
    """Channel from given scatterer positions (semi-deterministic clusters).

    Parameters
    ----------
    sim: the :class:`~propagon.simulation.Simulation` (carrier, scenario path
        loss and shadowing, atmosphere).
    scatterers: ``(P, 3)`` last-bounce scatterer positions (the RX side).
    first_bounce: optional ``(P, 3)`` first-bounce scatterers (TX side); default
        single bounce (the same point).
    powers: relative path powers (linear); default ``1 / (d_tx * d_rx)^2`` from
        the bistatic distances, so near scatterers are stronger.
    include_los: add the direct path.
    k_factor_db: power of the direct path relative to the scattered paths;
        default from the geometry (free-space ratio).
    xpr_db: cross-polarisation ratio of the scattered paths (random phases);
        ``None`` keeps the polarisation (perfect reflector, sign flip of phi).

    Delays, angles and phases follow the exact geometry at every snapshot, so
    moving terminals see drifting paths. The total power follows the scenario
    path loss and shadowing of the link (``sim.large_scale``).
    """
    from .simulation import Channel
    lbs = np.atleast_2d(np.asarray(scatterers, dtype=float))
    fbs = lbs if first_bounce is None else np.atleast_2d(np.asarray(first_bounce, dtype=float))
    if fbs.shape != lbs.shape:
        raise ValueError("first_bounce must have the same shape as scatterers")
    T = rx.track.n_snapshots
    P = rx.track.positions
    Ptx = tx.positions(T)
    lam = wavelength(sim.fc)
    k0 = 2 * np.pi / lam
    tx_arr = tx.array.with_fc(sim.fc)
    rx_arr = rx.array.with_fc(sim.fc)
    R_tx = rotation_matrix(*tx.orientations(T).T)
    R_rx = rotation_matrix(*rx.track.orientations.T)
    E_tx = tx_arr.positions_gcs(R_tx)
    E_rx = rx_arr.positions_gcs(R_rx)
    rng = np.random.default_rng(seed)
    n = lbs.shape[0]
    mid = np.linalg.norm(lbs - fbs, axis=1)                          # (n,)
    vt = fbs[None] - Ptx[:, None]                                    # (T, n, 3)
    vr = lbs[None] - P[:, None]
    dt_ = np.linalg.norm(vt, axis=-1)
    dr_ = np.linalg.norm(vr, axis=-1)
    length = dt_ + mid[None] + dr_                                   # (T, n)
    uD = vt / dt_[..., None]
    uA = vr / dr_[..., None]
    if powers is None:
        pw = 1.0 / np.maximum(dt_[0] * (dr_[0] + mid), 1e-9) ** 2
    else:
        pw = np.asarray(powers, dtype=float)
        if pw.size != n:
            raise ValueError("one power per scatterer")
    d_los = np.linalg.norm(Ptx - P, axis=1)
    if include_los:
        if k_factor_db is None:
            p_los = 1.0 / d_los[0] ** 2
        else:
            p_los = 10 ** (k_factor_db / 10) * pw.sum()
        pw_all = np.concatenate([[p_los], pw])
    else:
        pw_all = pw
    pw_all = pw_all / pw_all.sum()
    if xpr_db is None:
        jones = np.tile(np.array([1.0, 0.0, 0.0, -1.0], dtype=complex), (n, 1))
    else:
        ik = 10 ** (-xpr_db / 20)
        ph = np.exp(1j * rng.uniform(-np.pi, np.pi, (n, 4)))
        jones = ph * np.array([1.0, ik, ik, 1.0])
    paths_c, paths_d = [], []
    if include_los:
        u = (Ptx - P) / d_los[:, None]
        frt, frp = rx_arr.field_gcs(u, R_rx)
        ftt, ftp = tx_arr.field_gcs(-u, R_tx)
        pol = frt[:, :, None] * ftt[:, None] - frp[:, :, None] * ftp[:, None]
        phase = (np.exp(-1j * k0 * d_los)[:, None, None]
                 * np.exp(1j * k0 * np.einsum("tk,tuk->tu", u, E_rx))[:, :, None]
                 * np.exp(1j * k0 * np.einsum("tk,tsk->ts", -u, E_tx))[:, None, :])
        paths_c.append(pol * phase)
        paths_d.append(d_los / SPEED_OF_LIGHT)
    for i in range(n):
        frt, frp = rx_arr.field_gcs(uA[:, i], R_rx)                 # (T, U)
        ftt, ftp = tx_arr.field_gcs(uD[:, i], R_tx)                 # (T, S)
        j = jones[i]
        pol = (frt[:, :, None] * (j[0] * ftt + j[1] * ftp)[:, None]
               + frp[:, :, None] * (j[2] * ftt + j[3] * ftp)[:, None])
        phase = (np.exp(-1j * k0 * length[:, i])[:, None, None]
                 * np.exp(1j * k0 * np.einsum("tk,tuk->tu", uA[:, i], E_rx))[:, :, None]
                 * np.exp(1j * k0 * np.einsum("tk,tsk->ts", uD[:, i], E_tx))[:, None, :])
        paths_c.append(pol * phase)
        paths_d.append(length[:, i] / SPEED_OF_LIGHT)
    coeff = np.stack(paths_c, axis=-1) * np.sqrt(pw_all)[None, None, None]
    ls = sim.large_scale(tx, rx)
    coeff = coeff * (10 ** (-np.asarray(ls["loss_db"], dtype=float) / 20)).reshape(-1, 1, 1, 1)
    delays = np.stack(paths_d, axis=-1)
    ang = {}
    for key, vecs in (("a", uA[0]), ("d", uD[0])):
        z, a = angles_of(vecs)
        ang["ao" + key] = np.rad2deg(a)
        ang["zo" + key] = np.rad2deg(z)
    if include_los:
        zl, al = angles_of((Ptx[0] - P[0])[None])
        zd, ad = angles_of((P[0] - Ptx[0])[None])
        ang = {"aoa": np.concatenate([np.rad2deg(al), ang["aoa"]]),
               "zoa": np.concatenate([np.rad2deg(zl), ang["zoa"]]),
               "aod": np.concatenate([np.rad2deg(ad), ang["aod"]]),
               "zod": np.concatenate([np.rad2deg(zd), ang["zod"]])}
    info = dict(power=pw_all, scatterers=lbs, first_bounce=fbs, **ang)
    ch = Channel(coeff=coeff, delays=delays, fc=sim.fc, times=rx.track.times,
                 rx_positions=P, tx_position=Ptx[0], state="LOS" if include_los else "NLOS",
                 los=include_los, loss_db=np.asarray(ls["loss_db"]), lsp={}, path_info=info)
    ch.lsp = channel_lsps(ch)
    return ch


def lsp_map(sim, tx, x, y, z: float = 1.5, state: str | None = None) -> dict:
    """Spatially consistent large-scale parameters on a grid.

    Returns ``x``, ``y`` and ``(ny, nx)`` maps of ``DS`` [s], ``ASD``, ``ASA``,
    ``ZSD``, ``ZSA`` [deg], ``K`` [dB], ``SF`` [dB], ``loss`` [dB] and the
    propagation ``state`` (0 NLOS, 1 LOS, 2 O2I). ``state`` forces one state.
    """
    from .layout import Receiver
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keys = ("DS", "ASD", "ASA", "ZSD", "ZSA", "K", "SF")
    out = {k: np.full((y.size, x.size), np.nan) for k in keys}
    out["loss"] = np.full((y.size, x.size), np.nan)
    out["state"] = np.zeros((y.size, x.size), dtype=int)
    code = {"NLOS": 0, "LOS": 1, "O2I": 2}
    for iy, yy in enumerate(y):
        for ix, xx in enumerate(x):
            rx = Receiver(position=[xx, yy, z], name=f"map{ix}_{iy}")
            ls = sim.large_scale(tx, rx, force_state=state) if state else sim.large_scale(tx, rx)
            for k in keys:
                out[k][iy, ix] = ls["lsp"].get(k, np.nan)
            out["loss"][iy, ix] = float(np.ravel(ls["loss_db"])[0])
            out["state"][iy, ix] = code[ls["state"]]
    out["x"], out["y"] = x, y
    return out
