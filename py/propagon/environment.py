"""Human and vehicle blockage, rain and foliage losses.

* Blockage: TR 38.901 V19.5.0 Clause 7.6.4. Model A (stochastic angular
  blocking regions around the UT: one self-blocking region of 30 dB, plus
  ``K`` non-self-blocking regions with knife-edge attenuation, eq. (7.6-20) to
  (7.6-27), Tables 7.6.4.1-1/-2/-3) and Model B (rectangular screens placed on
  the map, four-edge knife-edge diffraction, eq. (7.6-29)/(7.6-30), Table
  7.6.4.2-5 blocker sizes). Spatial/temporal consistency of Model A blockers
  (Step d) is not modelled: one draw per call.
* Rain: Recommendation ITU-R P.838-3 (03/2005), specific attenuation
  ``gamma = k R^alpha`` with k and alpha from eq. (2)-(5), 1-1000 GHz.
* Foliage: Recommendation ITU-R P.833-10 (09/2021): woodland with one
  terminal inside, eq. (1)-(2); slant/horizontal foliage paths, eq. (3)-(4)
  (Austrian pine fit, Table 2); single vegetative obstruction, eq. (7); and
  the 60.5 GHz single-tree attenuation distributions of Table 11.

All functions return losses in dB (positive numbers).
"""
from __future__ import annotations

import numpy as np

from .geometry import wavelength

# --------------------------------------------------------------------------- #
# Blockage, TR 38.901 Clause 7.6.4
# --------------------------------------------------------------------------- #
SELF_BLOCKING = {          # Table 7.6.4.1-1: phi'_sb, x_sb, theta'_sb, y_sb (degrees, UT LCS)
    "portrait": (260.0, 120.0, 100.0, 80.0),
    "landscape": (40.0, 160.0, 110.0, 75.0),
}
BLOCKERS = {               # Table 7.6.4.2-5: (width, height) in metres
    "human": (0.3, 1.7), "vehicle": (4.8, 1.4), "agv": (3.0, 1.5), "robot": (2.0, 0.2),
}
CORRELATION_DISTANCE = {   # Table 7.6.4.1-4 (m), for the blocker centre
    ("outdoor", "LOS"): 10, ("outdoor", "NLOS"): 10, ("outdoor", "O2I"): 5,
    ("InH", "LOS"): 5, ("InH", "NLOS"): 5,
}


def _wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def blocking_regions(scenario="UMi", k_block=4, rng=None):
    """Non-self-blocking regions of Model A, Step b (Table 7.6.4.1-2): array
    ``(K, 5)`` of (phi_k, x_k, theta_k, y_k, r) in degrees and metres (GCS)."""
    rng = np.random.default_rng(rng)
    indoor = scenario.startswith("InH")
    out = np.empty((k_block, 5))
    out[:, 0] = rng.uniform(0, 360, k_block)
    out[:, 1] = rng.uniform(15, 45, k_block) if indoor else rng.uniform(5, 15, k_block)
    out[:, 2] = 90.0
    out[:, 3] = rng.uniform(5, 15, k_block) if indoor else 5.0
    out[:, 4] = 2.0 if indoor else 10.0
    return out


def _edge_term(angle_deg, r, lam, sign):
    a = np.deg2rad(np.asarray(angle_deg, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.sqrt(np.maximum(np.pi / lam * r * (1 / np.cos(a) - 1), 0))
    return np.arctan(sign * np.pi / 2 * v) / np.pi


def blockage_model_a(aoa, zoa, fc, scenario="UMi", mode="portrait", k_block=4, regions=None,
                     ut_orientation=0.0, self_blocking=True, rng=None):
    """Model A attenuation (dB) of each path with arrival azimuth ``aoa`` and
    zenith ``zoa`` (degrees, GCS). ``mode``: self-blocking ``"portrait"`` or
    ``"landscape"``; ``ut_orientation``: UT bearing (degrees) that turns the
    UT-LCS self-blocking region into GCS; ``regions``: from
    :func:`blocking_regions` (drawn if ``None``). Returns ``(loss_db,
    regions)``."""
    aoa = np.asarray(aoa, float)
    zoa = np.asarray(zoa, float)
    lam = wavelength(fc)
    loss = np.zeros(np.broadcast(aoa, zoa).shape)
    if self_blocking and mode:
        ph_sb, x_sb, th_sb, y_sb = SELF_BLOCKING[mode]
        inside = (np.abs(_wrap(aoa - ut_orientation - ph_sb)) < x_sb / 2) & (np.abs(zoa - th_sb) < y_sb / 2)
        loss = loss + np.where(inside, 30.0, 0.0)
    if regions is None:
        regions = blocking_regions(scenario, k_block, rng)
    for ph_k, x_k, th_k, y_k, r in regions:
        dphi = _wrap(aoa - ph_k)
        dth = zoa - th_k
        act = (np.abs(dphi) < x_k) & (np.abs(dth) < y_k)
        if not act.any():
            continue
        A1, A2 = dphi - x_k / 2, dphi + x_k / 2        # eq. (7.6-24), (7.6-25) (A1 = phi - (phi_k + x_k/2))
        Z1, Z2 = dth - y_k / 2, dth + y_k / 2
        # Table 7.6.4.1-3: inside the blocker both signs +, otherwise - for the nearer edge
        sA1 = np.where(A1 > 0, -1.0, 1.0)
        sA2 = np.where(A2 < 0, -1.0, 1.0)
        sZ1 = np.where(Z1 > 0, -1.0, 1.0)
        sZ2 = np.where(Z2 < 0, -1.0, 1.0)
        F = ((_edge_term(A1, r, lam, sA1) + _edge_term(A2, r, lam, sA2))
             * (_edge_term(Z1, r, lam, sZ1) + _edge_term(Z2, r, lam, sZ2)))
        with np.errstate(divide="ignore"):
            L = -20 * np.log10(np.maximum(1 - F, 1e-6))
        loss = loss + np.where(act, L, 0.0)
    return loss, regions


def _knife(d1, d2, r, lam, sign):
    return np.arctan(sign * np.pi / 2 * np.sqrt(np.maximum(np.pi / lam * (d1 + d2 - r), 0))) / np.pi


def screen_loss(src, rx, centre, width, height, fc, los=True):
    """Model B loss (dB) of one rectangular screen for paths arriving at
    ``rx`` from ``src`` (``(P, 3)``; the TX for the direct path, the last
    interaction point otherwise). The screen is vertical, centred at
    ``centre`` and turned to face each path (Step b). ``los=True`` uses the
    direct-path form of eq. (7.6-30) (D1 + D2 - r); ``False`` the NLOS form
    (D1 - r'), with r' the screen-receiver distance along the path."""
    lam = wavelength(fc)
    src = np.atleast_2d(np.asarray(src, float))
    rx = np.asarray(rx, float)
    c = np.asarray(centre, float)
    u = src - rx                                      # from RX towards the source
    uh = u[:, :2]
    Lh = np.linalg.norm(uh, axis=1)
    eh = uh / np.maximum(Lh, 1e-9)[:, None]           # horizontal path direction
    nh = np.stack([-eh[:, 1], eh[:, 0]], 1)           # horizontal screen direction
    cr = c - rx
    s_c = cr[:2] @ eh.T                               # along-path coordinate of the screen
    t_c = cr[:2] @ nh.T                                       # lateral offset
    # path line in the side view (s, z) and top view (s, t): from RX (0, 0) to source (Lh, u_z) / (Lh, 0)
    z_path = u[:, 2] * np.where(Lh > 0, s_c / np.maximum(Lh, 1e-9), 0)
    front = (s_c > 0) & (s_c < Lh)
    w2, h2 = width / 2, height / 2
    zc = cr[2]
    # edge coordinates
    side = [(s_c, zc + h2), (s_c, zc - h2)]
    top = [(s_c, t_c + w2), (s_c, t_c - w2)]
    if los:
        r_side = np.hypot(Lh, u[:, 2])
        r_top = Lh

        def d12(es, ez, Ls, Lz):
            return np.hypot(es, ez), np.hypot(Ls - es, Lz - ez)
        D_side = [d12(s, z, Lh, u[:, 2]) for s, z in side]
        D_top = [d12(s, t, Lh, 0 * Lh) for s, t in top]
    else:
        r_side = r_top = s_c                     # r': screen-RX distance projected on the path
        D_side = [(np.hypot(s, z), 0 * s) for s, z in side]
        D_top = [(np.hypot(s, t), 0 * s) for s, t in top]
    hit_side = (z_path <= zc + h2) & (z_path >= zc - h2)
    hit_top = np.abs(t_c) <= w2

    def pair(D, r, hit):
        a = D[0][0] + D[0][1]
        b = D[1][0] + D[1][1]
        near_first = a <= b
        s1 = np.where(hit, 1.0, np.where(near_first, -1.0, 1.0))
        s2 = np.where(hit, 1.0, np.where(near_first, 1.0, -1.0))
        return _knife(D[0][0], D[0][1], r, lam, s1) + _knife(D[1][0], D[1][1], r, lam, s2)

    F = pair(D_side, r_side, hit_side) * pair(D_top, r_top, hit_top)
    with np.errstate(divide="ignore"):
        L = -20 * np.log10(np.maximum(1 - F, 1e-6))
    return np.where(front, L, 0.0)


def blockage_model_b(paths, blockers, kind="human"):
    """Apply Model B to a :class:`~propagon.raytrace.Paths` object in place
    of a copy: ``blockers`` is ``(K, 2)`` ground positions (screen centres at
    half the blocker height) or ``(K, 3)`` centres; ``kind`` one of
    :data:`BLOCKERS` or ``(width, height)``. Losses of all screens add in dB
    (Step b). Returns ``(new_paths, loss_db (N, P))``."""
    import dataclasses
    w, h = BLOCKERS[kind] if isinstance(kind, str) else kind
    b = np.atleast_2d(np.asarray(blockers, float))
    if b.shape[1] == 2:
        b = np.column_stack([b, np.full(len(b), h / 2)])
    N, P = paths.valid.shape
    loss = np.zeros((N, P))
    for i in range(N):
        v = paths.valid[i]
        if not v.any():
            continue
        rx = paths.rx[i]
        src = rx + paths.doa[i] * np.where(paths.kind[i] == 0, np.linalg.norm(paths.tx - rx), 1e3)[:, None]
        last = np.full((P, 3), np.nan)
        for p_ in range(P):
            pts = paths.points[i, p_]
            ok = ~np.isnan(pts).any(-1)
            if ok.any():
                last[p_] = pts[np.where(ok)[0][-1]]
        src = np.where(np.isnan(last), src, last)
        is_los = paths.kind[i] == 0
        for c in b:
            Ll = screen_loss(paths.tx[None].repeat(P, 0), rx, c, w, h, paths.fc, los=True)
            Ln = screen_loss(src, rx, c, w, h, paths.fc, los=False)
            loss[i] += np.where(is_los, Ll, Ln) * v
    a = paths.a * 10 ** (-loss / 20)[..., None, None]
    info = dict(paths.info, blockage_db=loss)
    return dataclasses.replace(paths, a=a, info=info), loss


# --------------------------------------------------------------------------- #
# Rain, ITU-R P.838-3
# --------------------------------------------------------------------------- #
_P838 = {   # Tables 1-4: rows (a_j, b_j, c_j); then (m, c)
    "kH": ([(-5.33980, -0.10008, 1.13098), (-0.35351, 1.26970, 0.45400),
            (-0.23789, 0.86036, 0.15354), (-0.94158, 0.64552, 0.16817)], (-0.18961, 0.71147)),
    "kV": ([(-3.80595, 0.56934, 0.81061), (-3.44965, -0.22911, 0.51059),
            (-0.39902, 0.73042, 0.11899), (0.50167, 1.07319, 0.27195)], (-0.16398, 0.63297)),
    "aH": ([(-0.14318, 1.82442, -0.55187), (0.29591, 0.77564, 0.19822), (0.32177, 0.63773, 0.13164),
            (-5.37610, -0.96230, 1.47828), (16.1721, -3.29980, 3.43990)], (0.67849, -1.95537)),
    "aV": ([(-0.07771, 2.33840, -0.76284), (0.56727, 0.95545, 0.54039), (-0.20238, 1.14520, 0.26809),
            (-48.2991, 0.791669, 0.116226), (48.5833, 0.791459, 0.116479)], (-0.053739, 0.83433)),
}


def _p838(name, f):
    rows, (m, c) = _P838[name]
    lf = np.log10(f)
    s = sum(a * np.exp(-((lf - b) / cc) ** 2) for a, b, cc in rows) + m * lf + c
    return 10 ** s if name.startswith("k") else s


def rain_coefficients(f_ghz, elevation_deg=0.0, tilt_deg=None, polarization="V"):
    """``(k, alpha)`` of ITU-R P.838-3 for 1-1000 GHz. ``polarization``:
    ``"H"``, ``"V"`` or ``"C"`` (circular, tilt 45 degrees); or give the
    polarization ``tilt_deg`` directly (eq. (4)-(5))."""
    f = np.asarray(f_ghz, float)
    kH, kV, aH, aV = _p838("kH", f), _p838("kV", f), _p838("aH", f), _p838("aV", f)
    if tilt_deg is None:
        tilt_deg = {"H": 0.0, "V": 90.0, "C": 45.0}[polarization.upper()]
    ce = np.cos(np.deg2rad(elevation_deg)) ** 2 * np.cos(np.deg2rad(2 * tilt_deg))
    k = (kH + kV + (kH - kV) * ce) / 2
    alpha = (kH * aH + kV * aV + (kH * aH - kV * aV) * ce) / (2 * k)
    return k, alpha


def rain_loss(fc, rain_rate_mmh, distance_m, elevation_deg=0.0, polarization="V"):
    """Rain loss (dB) over ``distance_m`` for a uniform rain rate (mm/h):
    ``gamma_R d`` with ``gamma_R = k R^alpha`` dB/km (P.838-3 eq. (1)). For
    long links the effective path length of P.530 should be used instead."""
    k, a = rain_coefficients(fc / 1e9, elevation_deg, polarization=polarization)
    return k * np.asarray(rain_rate_mmh, float) ** a * np.asarray(distance_m, float) / 1e3


# --------------------------------------------------------------------------- #
# Foliage, ITU-R P.833-10
# --------------------------------------------------------------------------- #
WOODLAND_AM = {   # eq. (2) A_m = A1 f^alpha (f in MHz), Section 2.1
    "rio-tropical": (0.18, 0.752),        # 900-1800 MHz
    "mulhouse-forest": (1.15, 0.43),      # 900-2200 MHz
    "st-petersburg-mixed": (1.37, 0.42),  # 105.9-2117.5 MHz
}
WOODLAND_TABLE1 = {  # Table 1: f (MHz) -> (gamma dB/m, A_m dB), mixed forest
    105.9: (0.04, 9.4), 466.475: (0.12, 18.0), 949.0: (0.17, 26.5), 1852.2: (0.30, 29.0), 2117.5: (0.34, 34.1),
}
TREE_60GHZ = {    # Table 11: Weibull (a, b) of attenuation (dB) through one tree at 60.5 GHz
    "summer": {"european-nettle": (27.05, 7.13), "birch": (27.53, 7.16), "english-oak": (27.92, 14.91),
               "southern-magnolia": (27.34, 7.92), "santa-maria": (28.37, 6.54), "white-ash": (24.0, 4.66),
               "serbian-spruce": (35.31, 11.8)},
    "winter": {"european-nettle": (22.23, 5.9), "birch": (22.11, 3.41), "english-oak": (25.77, 5.78)},
}


def woodland_loss(fc, depth_m, gamma_db_m, a_m=None, site="mulhouse-forest"):
    """Excess loss (dB) for a terminal ``depth_m`` inside woodland, eq. (1):
    ``A_m (1 - exp(-d gamma / A_m))``. ``a_m`` defaults to eq. (2) with the
    ``site`` fit (measured 0.1-2.2 GHz)."""
    if a_m is None:
        A1, al = WOODLAND_AM[site]
        a_m = A1 * (fc / 1e6) ** al
    d = np.asarray(depth_m, float)
    return a_m * (1 - np.exp(-d * gamma_db_m / a_m))


def foliage_path_loss(fc, depth_m, elevation_deg, A=0.25, B=0.39, C=0.25, E=0.0, G=0.05):
    """Foliage loss (dB) on horizontal and slant paths, eq. (3)
    ``A f^B d^C (theta + E)^G`` (f in MHz); defaults are the Austrian pine
    fit of Table 2 (eq. (4))."""
    return A * (fc / 1e6) ** B * np.asarray(depth_m, float) ** C * (np.asarray(elevation_deg, float) + E) ** G


def single_tree_loss(depth_m, gamma_db_m, max_db=None):
    """Single vegetative obstruction, eq. (7): ``d gamma``, capped at the loss
    of the lowest-loss other path (e.g. diffraction around the canopy)."""
    a = np.asarray(depth_m, float) * gamma_db_m
    return a if max_db is None else np.minimum(a, max_db)


def tree_attenuation_60ghz(tree="birch", season="summer", size=None, rng=None):
    """Random attenuation (dB) through one tree at 60.5 GHz from the Weibull
    fits of Table 11 (``F(x) = 1 - exp(-(x/a)^b)``)."""
    a, b = TREE_60GHZ[season][tree]
    rng = np.random.default_rng(rng)
    return a * rng.weibull(b, size)


def table_sources() -> dict:
    """The documents the blockage, rain and foliage tables come from."""
    return {
        "blockage": "3GPP TR 38.901 V19.5.0 Clause 7.6.4",
        "rain": "Recommendation ITU-R P.838-3 (03/2005)",
        "foliage": "Recommendation ITU-R P.833-10 (09/2021)",
    }


__all__ = ["blockage_model_a", "blockage_model_b", "blocking_regions", "screen_loss", "rain_coefficients",
           "rain_loss", "woodland_loss", "foliage_path_loss", "single_tree_loss", "tree_attenuation_60ghz",
           "BLOCKERS", "SELF_BLOCKING"]
