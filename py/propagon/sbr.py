"""Shoot-and-bounce radio maps (2.13.1).

:func:`propagon.radiomap.radio_map` traces exact paths from every transmitter to
every map point (the image method), which gives noise-free values but costs one
trace per point. ``radio_map(..., method="sbr")`` instead shoots ``samples``
rays from each transmitter, follows them through reflections and wall crossings
and adds the power of every ray that crosses the map surface into the cell it
crosses: a Monte Carlo estimate of the mean path gain over each cell, as in
NVIDIA Sionna RT's ``RadioMapSolver``. The run time no longer grows with the
number of cells.

Estimator
---------
Rays leave the transmitter on a Fibonacci sphere (``samples`` directions, each
carrying the solid angle ``4 pi / samples``). A ray carries its field vector,
starting from the transmit pattern (precoder included) in its direction, and
changes it at every reflection (TE and TM Fresnel or slab coefficients, the
roughness and scattering losses of the ray tracer) and wall crossing (thin-slab
transmission). A ray that crosses a cell of area ``A`` at angle ``theta`` to the
cell normal adds

    lambda^2 / (4 pi) * |E|^2 / (samples * |cos theta| * A)

to the cell's path gain: the power density of the ray tube averaged over the
cell, times the effective area of an isotropic antenna. Paths that diffract or
scatter diffusely are not shot (use the exact ``method="paths"`` for those).

Speed
-----
With `numba <https://numba.pydata.org>`_ installed (``pip install
propagon[fast]``) the rays run in a compiled kernel on all CPU cores; without it
the same algorithm runs as NumPy array code on the ray tracer's BVH (slower,
but it works everywhere, also in the browser).

Surfaces: planar grids (:func:`~propagon.radiomap.plane`, flat
:func:`~propagon.radiomap.ground`) and triangle meshes
(:func:`~propagon.radiomap.mesh`).
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import phi_hat, theta_hat, wavelength
from .kernels import bvh_arrays as _bvh_arrays

from .kernels import HAVE_NUMBA

if HAVE_NUMBA:
    import numba
    from numba import njit, prange

GOLDEN = math.pi * (3.0 - math.sqrt(5.0))
N_COS = 2049                            # samples of the coefficient tables in cos(theta_i)
D_ANG = 1.0                             # pattern table step (degrees)


# --------------------------------------------------------------------------- #
# Tables: coefficients per material, antenna fields per direction
# --------------------------------------------------------------------------- #

def _coefficient_tables(tracer, fc):
    """Reflection and transmission coefficients ``(Mt, N_COS)`` per material
    (scene materials, then the ground) on a grid of incidence cosines."""
    from .materials import slab_coefficients
    from .raytrace import SPEED_OF_LIGHT, fresnel_coefficients

    sc = tracer.scene
    mats = list(sc.materials) + [sc.ground_material]
    idx = list(range(len(sc.materials))) + [-1]
    c = np.linspace(0.0, 1.0, N_COS)
    k0 = 2 * np.pi * fc / SPEED_OF_LIGHT
    rte = np.zeros((len(mats), N_COS), complex)
    rtm = np.zeros_like(rte)
    tte = np.zeros_like(rte)
    ttm = np.zeros_like(rte)
    absorb = np.zeros(len(mats), np.bool_)
    for j, (m, mi) in enumerate(zip(mats, idx)):
        if getattr(m, "absorber", False):
            absorb[j] = True
            continue
        te, tm = fresnel_coefficients(m.permittivity(fc, warn=False), c)
        te, tm = np.asarray(te, complex), np.asarray(tm, complex)
        if mi >= 0:
            if tracer.wall_model == "slab":
                te, tm, _, _ = slab_coefficients(m, fc, c)
            _, _, a, b = slab_coefficients(m, fc, np.maximum(c, 1e-6))
            tte[j], ttm[j] = a, b
        sig = float(tracer._sigma(np.array([mi]))[0])
        S = float(tracer._scat(np.array([mi]))[0])
        rough = np.exp(-2 * (k0 * sig * c) ** 2) * np.sqrt(max(1 - S ** 2, 0.0))
        rte[j], rtm[j] = te * rough, tm * rough
    return rte, rtm, tte, ttm, absorb


def _grid_dirs():
    th = np.radians(np.arange(0.0, 180.0 + 1e-9, D_ANG))
    ph = np.radians(np.arange(-180.0, 180.0 + 1e-9, D_ANG))
    T, P = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    return T, P, d


def _tx_table(site, fc, precoders):
    """Transmit field vectors ``(B, n_theta, n_phi, 3)`` (global frame) of a
    site for each beam, on the pattern grid."""
    from .radiomap import _port_response
    T, P, d = _grid_dirs()
    th, ph = theta_hat(T, P), phi_hat(P)
    ant = site.antenna.with_fc(fc) if site.antenna is not None else None
    if ant is None:
        if precoders is not None:
            raise ValueError("a precoder needs a site antenna")
        return th[None].astype(np.complex128)
    orient = (getattr(site, "azimuth_deg", 0.0), getattr(site, "downtilt_deg", 0.0), 0.0)
    F = _port_response(ant, d, orient)                               # (nt, np, 2, ports)
    if precoders is None:
        Ft = F[..., 0][None]                                         # first port (1, nt, np, 2)
    else:
        W = np.atleast_2d(np.asarray(precoders, complex))
        W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-30)
        if W.shape[1] != ant.n_ports:
            raise ValueError(f"precoder length {W.shape[1]} != {ant.n_ports} antenna ports")
        Ft = np.einsum("tpjq,bq->btpj", F, W)
    return Ft[..., 0, None] * th[None] + Ft[..., 1, None] * ph[None]


def _rx_table(rx_antenna, fc):
    """Receive pattern ``(n_theta, n_phi, 3)``: the vector a field is projected
    on (``theta_hat F_theta + phi_hat F_phi``), indexed by arrival direction."""
    if rx_antenna is None:
        return None
    ant = rx_antenna.with_fc(fc)
    if ant.n_ports != 1:
        raise ValueError("rx_antenna must have one port")
    T, P, d = _grid_dirs()
    ft, fp = ant.field_gcs(d, (0.0, 0.0, 0.0))
    return (ft[..., 0, None] * theta_hat(T, P) + fp[..., 0, None] * phi_hat(P)).astype(np.complex128)


def _surface_geometry(surface, scene):
    """Plane parameters or measurement triangles of a map surface."""
    kind = surface.kind
    if kind == "plane":
        ax = surface.info["axes"]
        du, dv = surface.info["cell_size"]
        ny, nx = surface.shape
        c = surface.info["center"]
        return dict(mode="plane", c=np.asarray(c, float), ex=ax[0], ey=ax[1], n=ax[2], du=du, dv=dv, nx=nx, ny=ny,
                    u0=float(surface.u[0]) - du / 2, v0=float(surface.v[0]) - dv / 2)
    if kind == "ground":
        if getattr(scene, "terrain", None) is not None:
            raise ValueError("method='sbr' needs a flat map: this ground follows terrain (use method='paths')")
        x, y = surface.u, surface.v
        dx = float(np.diff(x).mean()) if len(x) > 1 else 1.0
        dy = float(np.diff(y).mean()) if len(y) > 1 else 1.0
        z = float(surface.points[0, 2])
        return dict(mode="plane", c=np.array([0.0, 0.0, z]), ex=np.array([1.0, 0, 0]), ey=np.array([0, 1.0, 0]),
                    n=np.array([0, 0, 1.0]), du=dx, dv=dy, nx=len(x), ny=len(y),
                    u0=float(x[0]) - dx / 2, v0=float(y[0]) - dy / 2)
    if kind == "mesh":
        return dict(mode="mesh", tris=np.asarray(surface.info["triangles"], float))
    raise ValueError(f"method='sbr' needs a planar grid or a mesh surface, not {kind!r} (use method='paths')")


# --------------------------------------------------------------------------- #
# NumPy implementation (reference; also the browser path)
# --------------------------------------------------------------------------- #

def _lookup(tab, d):
    """Bilinear lookup of a direction table ``(..., n_theta, n_phi, 3)`` at
    unit directions ``d (N, 3)``: ``(..., N, 3)``."""
    th = np.degrees(np.arccos(np.clip(d[:, 2], -1, 1))) / D_ANG
    ph = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 180.0) / D_ANG
    nt, npp = tab.shape[-3], tab.shape[-2]
    i0 = np.clip(np.floor(th).astype(int), 0, nt - 2)
    j0 = np.clip(np.floor(ph).astype(int), 0, npp - 2)
    a, b = (th - i0)[:, None], (ph - j0)[:, None]
    return ((1 - a) * (1 - b) * tab[..., i0, j0, :] + a * (1 - b) * tab[..., i0 + 1, j0, :]
            + (1 - a) * b * tab[..., i0, j0 + 1, :] + a * b * tab[..., i0 + 1, j0 + 1, :])


def _interp(tab, mat, c):
    x = np.clip(c, 0, 1) * (N_COS - 1)
    i = np.minimum(x.astype(int), N_COS - 2)
    f = x - i
    return (1 - f) * tab[mat, i] + f * tab[mat, i + 1]


def _fib(i, N):
    z = 1.0 - (2.0 * i + 1.0) / N
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    p = GOLDEN * i
    return np.stack([r * np.cos(p), r * np.sin(p), z], -1)


def _sbr_numpy(tx, tables, geo, tracer, samples, max_refl, max_trans, use_ground, ground_z, chunk=200_000):
    rte, rtm, tte, ttm, absorb, txtab, rxtab = tables
    faces = tracer.faces
    bvh = tracer.bvh
    if bvh is None:
        from .rtcore import BVH
        bvh = BVH(tracer.tris)
    B = txtab.shape[0]
    plane = geo["mode"] == "plane"
    if plane:
        M = geo["nx"] * geo["ny"]
        area = geo["du"] * geo["dv"]
    else:
        from .rtcore import BVH
        mt = geo["tris"]
        mbvh = BVH(mt)
        nrm = np.cross(mt[:, 1] - mt[:, 0], mt[:, 2] - mt[:, 0])
        marea = 0.5 * np.linalg.norm(nrm, axis=1)
        mnorm = nrm / np.maximum(2 * marea[:, None], 1e-15)
        M = len(mt)
    acc = np.zeros((B, M))
    GND = len(rte) - 1
    for s0 in range(0, samples, chunk):
        idx = np.arange(s0, min(samples, s0 + chunk))
        d = _fib(idx, samples)
        o = np.repeat(np.asarray(tx, float)[None], len(d), 0)
        E = np.moveaxis(_lookup(txtab, d), 0, 1)                         # (n, B, 3)
        nr = np.zeros(len(d), int)
        nt = np.zeros(len(d), int)
        while len(d):
            t, tri = bvh.closest_hit(o, d, min_distance=1e-4)
            face = (np.where(tri >= 0, faces.tri_face[np.maximum(tri, 0)], -1) if len(faces.tri_face)
                    else np.full(len(tri), -1))
            if use_ground:
                with np.errstate(divide="ignore", invalid="ignore"):
                    tg = (ground_z - o[:, 2]) / d[:, 2]
                g = (tg > 1e-4) & (tg < t)
                t = np.where(g, tg, t)
                face = np.where(g, -2, face)
            # crossings of the map surface on this segment
            counts = np.full(len(d), True) if tracer.use_los else nr > 0           # los=False: only after a reflection
            if plane:
                dn = d @ geo["n"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    tp = ((geo["c"] - o) @ geo["n"]) / dn
                ok = counts & (np.abs(dn) > 1e-12) & (tp > 1e-6) & (tp < t)
                if ok.any():
                    p = o[ok] + tp[ok, None] * d[ok]
                    iu = np.floor(((p - geo["c"]) @ geo["ex"] - geo["u0"]) / geo["du"]).astype(int)
                    iv = np.floor(((p - geo["c"]) @ geo["ey"] - geo["v0"]) / geo["dv"]).astype(int)
                    inn = (iu >= 0) & (iu < geo["nx"]) & (iv >= 0) & (iv < geo["ny"])
                    cell = (iv * geo["nx"] + iu)[inn]
                    w = 1.0 / (np.abs(dn[ok][inn]) * area)
                    e = E[ok][inn]
                    if rxtab is not None:
                        rv = _lookup(rxtab, -d[ok][inn])                      # (k, 3)
                        pw = np.abs(np.einsum("kbi,ki->kb", e, rv)) ** 2
                    else:
                        pw = np.sum(np.abs(e) ** 2, -1)
                    for b in range(B):
                        acc[b] += np.bincount(cell, weights=pw[:, b] * w, minlength=M)
            else:
                live = np.nonzero(counts)[0]
                oo, dd, tt = o[live], d[live], t[live]
                for _ in range(4):                                           # up to 4 crossings per segment
                    th, mtri = mbvh.closest_hit(oo, dd, t_max=tt, min_distance=1e-6)
                    hit = mtri >= 0
                    if not hit.any():
                        break
                    li, mi = live[hit], mtri[hit]
                    cosn = np.abs(np.sum(d[li] * mnorm[mi], 1))
                    w = 1.0 / (np.maximum(cosn, 1e-6) * marea[mi])
                    e = E[li]
                    if rxtab is not None:
                        rv = _lookup(rxtab, -d[li])
                        pw = np.abs(np.einsum("kbi,ki->kb", e, rv)) ** 2
                    else:
                        pw = np.sum(np.abs(e) ** 2, -1)
                    for b in range(B):
                        acc[b] += np.bincount(mi, weights=pw[:, b] * w, minlength=M)
                    oo = oo[hit] + th[hit, None] * dd[hit]
                    tt = tt[hit] - th[hit]
                    dd, live = dd[hit], li
            hit = face != -1
            if not hit.any():
                break
            sel = np.nonzero(hit)[0]
            o2, d2, E2, f2, t2 = o[sel], d[sel], E[sel], face[sel], t[sel]
            nr2, nt2 = nr[sel], nt[sel]
            P = o2 + t2[:, None] * d2
            nn = np.where((f2 == -2)[:, None], [[0.0, 0.0, 1.0]], faces.normal[np.maximum(f2, 0)])
            mat = np.where(f2 == -2, GND, faces.material[np.maximum(f2, 0)])
            keep = ~absorb[mat]
            P, d2, E2, nn, mat, f2, nr2, nt2 = (a[keep] for a in (P, d2, E2, nn, mat, f2, nr2, nt2))
            kn = np.sum(d2 * nn, 1)
            cos_i = np.abs(kn)
            es = np.cross(d2, nn)
            ns = np.linalg.norm(es, axis=1)
            fb = np.cross(nn, np.where(np.abs(nn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
            es = np.where(ns[:, None] > 1e-9, es / np.maximum(ns, 1e-15)[:, None], fb / np.linalg.norm(fb, axis=1)[:, None])
            pi_ = np.cross(es, d2)
            Es = np.einsum("ni,nbi->nb", es, E2)
            Ep = np.einsum("ni,nbi->nb", pi_, E2)
            parts_o, parts_d, parts_E, parts_r, parts_t = [], [], [], [], []
            r_ok = nr2 < max_refl
            if r_ok.any():
                kr = d2 - 2 * kn[:, None] * nn
                pr = np.cross(es, kr)
                te = _interp(rte, mat, cos_i)[:, None]
                tm = _interp(rtm, mat, cos_i)[:, None]
                Er = te[..., None] * Es[..., None] * es[:, None] + tm[..., None] * Ep[..., None] * pr[:, None]
                m = r_ok
                parts_o.append(P[m] + 1e-4 * np.sign(-kn[m])[:, None] * nn[m])
                parts_d.append(kr[m]), parts_E.append(Er[m]), parts_r.append(nr2[m] + 1), parts_t.append(nt2[m])
            t_ok = (nt2 < max_trans) & (f2 != -2)
            if t_ok.any():
                a = _interp(tte, mat, cos_i)[:, None]
                b = _interp(ttm, mat, cos_i)[:, None]
                pt = np.cross(es, d2)
                Et = a[..., None] * Es[..., None] * es[:, None] + b[..., None] * Ep[..., None] * pt[:, None]
                m = t_ok
                parts_o.append(P[m] + 1e-4 * np.sign(kn[m])[:, None] * nn[m])
                parts_d.append(d2[m]), parts_E.append(Et[m]), parts_r.append(nr2[m]), parts_t.append(nt2[m] + 1)
            if not parts_o:
                break
            o, d, E = np.concatenate(parts_o), np.concatenate(parts_d), np.concatenate(parts_E)
            nr, nt = np.concatenate(parts_r), np.concatenate(parts_t)
    if not plane:
        return acc
    return acc


# --------------------------------------------------------------------------- #
# Compiled implementation
# --------------------------------------------------------------------------- #

if HAVE_NUMBA:
    from .kernels import _closest  # noqa: E402  (compiled BVH traversal)

    @njit(cache=True, inline="always")
    def _tab3(tab, b, d0, d1, d2, out):
        """Bilinear lookup of a (B, nt, np, 3) table at a unit direction."""
        th = math.degrees(math.acos(min(1.0, max(-1.0, d2)))) / 1.0
        ph = (math.degrees(math.atan2(d1, d0)) + 180.0) / 1.0
        nt, npp = tab.shape[1], tab.shape[2]
        i0 = min(max(int(math.floor(th)), 0), nt - 2)
        j0 = min(max(int(math.floor(ph)), 0), npp - 2)
        a, c = th - i0, ph - j0
        for k in range(3):
            out[k] = ((1 - a) * (1 - c) * tab[b, i0, j0, k] + a * (1 - c) * tab[b, i0 + 1, j0, k]
                      + (1 - a) * c * tab[b, i0, j0 + 1, k] + a * c * tab[b, i0 + 1, j0 + 1, k])

    @njit(cache=True, inline="always")
    def _coef(tab, m, c):
        x = min(max(c, 0.0), 1.0) * (tab.shape[1] - 1)
        i = min(int(x), tab.shape[1] - 2)
        f = x - i
        return (1 - f) * tab[m, i] + f * tab[m, i + 1]

    @njit(parallel=True, cache=True)
    def _sbr_kernel(tx, samples, n_chunks, txtab, rxtab, use_rx, rte, rtm, tte, ttm, absorb,
                    tri_face, f_norm, f_mat, lo, hi, c0, c1, leaf, lt, v0, e1, e2,
                    use_ground, ground_z, max_refl, max_trans, use_los,
                    mode, pc, pex, pey, pn, du, dv, nx, ny, u0, v0p,
                    mlo, mhi, mc0, mc1, mleaf, mlt, mv0, me1, me2, mnorm, marea, M):
        B = txtab.shape[0]
        GND = rte.shape[0] - 1
        acc = np.zeros((n_chunks, B, M))
        per = (samples + n_chunks - 1) // n_chunks
        gold = math.pi * (3.0 - math.sqrt(5.0))
        SMAX = 64
        for ch in prange(n_chunks):
            stack = np.empty(128, np.int64)
            # ray stack: origin, direction, field (B x 3), reflections, transmissions
            so = np.empty((SMAX, 3))
            sd = np.empty((SMAX, 3))
            sE = np.empty((SMAX, B, 3), np.complex128)
            sr = np.empty(SMAX, np.int64)
            st = np.empty(SMAX, np.int64)
            tmp = np.empty(3, np.complex128)
            rv = np.empty(3, np.complex128)
            E = np.empty((B, 3), np.complex128)
            i_end = min(samples, (ch + 1) * per)
            for i in range(ch * per, i_end):
                z = 1.0 - (2.0 * i + 1.0) / samples
                r = math.sqrt(max(0.0, 1.0 - z * z))
                p = gold * i
                so[0, 0], so[0, 1], so[0, 2] = tx[0], tx[1], tx[2]
                sd[0, 0], sd[0, 1], sd[0, 2] = r * math.cos(p), r * math.sin(p), z
                for b in range(B):
                    _tab3(txtab, b, sd[0, 0], sd[0, 1], sd[0, 2], tmp)
                    for k in range(3):
                        sE[0, b, k] = tmp[k]
                sr[0] = 0
                st[0] = 0
                sp = 1
                while sp > 0:
                    sp -= 1
                    ox, oy, oz = so[sp, 0], so[sp, 1], so[sp, 2]
                    dx, dy, dz = sd[sp, 0], sd[sp, 1], sd[sp, 2]
                    nrf, ntr = sr[sp], st[sp]
                    for b in range(B):
                        for k in range(3):
                            E[b, k] = sE[sp, b, k]
                    t, tri = _closest(ox, oy, oz, dx, dy, dz, 1e-4, 1e30, lo, hi, c0, c1, leaf, lt, v0, e1, e2, stack)
                    face = -1
                    if tri >= 0:
                        face = tri_face[tri]
                    if use_ground and dz != 0.0:
                        tg = (ground_z - oz) / dz
                        if tg > 1e-4 and tg < t:
                            t = tg
                            face = -2
                    # map crossings on this segment
                    if not use_los and nrf == 0:
                        pass
                    elif mode == 0:
                        dn = dx * pn[0] + dy * pn[1] + dz * pn[2]
                        if abs(dn) > 1e-12:
                            tp = ((pc[0] - ox) * pn[0] + (pc[1] - oy) * pn[1] + (pc[2] - oz) * pn[2]) / dn
                            if tp > 1e-6 and tp < t:
                                qx, qy, qz = ox + tp * dx - pc[0], oy + tp * dy - pc[1], oz + tp * dz - pc[2]
                                iu = int(math.floor((qx * pex[0] + qy * pex[1] + qz * pex[2] - u0) / du))
                                iv = int(math.floor((qx * pey[0] + qy * pey[1] + qz * pey[2] - v0p) / dv))
                                if iu >= 0 and iu < nx and iv >= 0 and iv < ny:
                                    w = 1.0 / (abs(dn) * du * dv)
                                    cell = iv * nx + iu
                                    if use_rx:
                                        _tab3(rxtab, 0, -dx, -dy, -dz, rv)
                                    for b in range(B):
                                        if use_rx:
                                            y = E[b, 0] * rv[0] + E[b, 1] * rv[1] + E[b, 2] * rv[2]
                                            pw = y.real * y.real + y.imag * y.imag
                                        else:
                                            pw = 0.0
                                            for k in range(3):
                                                pw += E[b, k].real ** 2 + E[b, k].imag ** 2
                                        acc[ch, b, cell] += pw * w
                    else:
                        tl = 1e-6
                        for _rep in range(8):
                            th_, mt = _closest(ox, oy, oz, dx, dy, dz, tl, t, mlo, mhi, mc0, mc1, mleaf, mlt,
                                               mv0, me1, me2, stack)
                            if mt < 0:
                                break
                            cn = abs(dx * mnorm[mt, 0] + dy * mnorm[mt, 1] + dz * mnorm[mt, 2])
                            w = 1.0 / (max(cn, 1e-6) * marea[mt])
                            if use_rx:
                                _tab3(rxtab, 0, -dx, -dy, -dz, rv)
                            for b in range(B):
                                if use_rx:
                                    y = E[b, 0] * rv[0] + E[b, 1] * rv[1] + E[b, 2] * rv[2]
                                    pw = y.real * y.real + y.imag * y.imag
                                else:
                                    pw = 0.0
                                    for k in range(3):
                                        pw += E[b, k].real ** 2 + E[b, k].imag ** 2
                                acc[ch, b, mt] += pw * w
                            tl = th_ + 1e-6
                    if face == -1:
                        continue
                    if face == -2:
                        nxv, nyv, nzv = 0.0, 0.0, 1.0
                        mat = GND
                    else:
                        nxv, nyv, nzv = f_norm[face, 0], f_norm[face, 1], f_norm[face, 2]
                        mat = f_mat[face]
                        if mat < 0:
                            mat = GND
                    if absorb[mat]:
                        continue
                    px, py, pz = ox + t * dx, oy + t * dy, oz + t * dz
                    kn = dx * nxv + dy * nyv + dz * nzv
                    ci = abs(kn)
                    ex, ey, ez = dy * nzv - dz * nyv, dz * nxv - dx * nzv, dx * nyv - dy * nxv
                    ns = math.sqrt(ex * ex + ey * ey + ez * ez)
                    if ns > 1e-9:
                        ex, ey, ez = ex / ns, ey / ns, ez / ns
                    else:
                        if abs(nxv) < 0.9:
                            ex, ey, ez = 0.0, nzv, -nyv
                        else:
                            ex, ey, ez = -nzv, 0.0, nxv
                        ns = math.sqrt(ex * ex + ey * ey + ez * ez)
                        ex, ey, ez = ex / ns, ey / ns, ez / ns
                    # p_i = e_s x k
                    pix, piy, piz = ey * dz - ez * dy, ez * dx - ex * dz, ex * dy - ey * dx
                    sgn = 1.0 if kn < 0 else -1.0
                    if nrf < max_refl and sp < SMAX:
                        rx_, ry_, rz_ = dx - 2 * kn * nxv, dy - 2 * kn * nyv, dz - 2 * kn * nzv
                        prx, pry, prz = ey * rz_ - ez * ry_, ez * rx_ - ex * rz_, ex * ry_ - ey * rx_
                        te = _coef(rte, mat, ci)
                        tm = _coef(rtm, mat, ci)
                        for b in range(B):
                            Es = ex * E[b, 0] + ey * E[b, 1] + ez * E[b, 2]
                            Ep = pix * E[b, 0] + piy * E[b, 1] + piz * E[b, 2]
                            sE[sp, b, 0] = te * Es * ex + tm * Ep * prx
                            sE[sp, b, 1] = te * Es * ey + tm * Ep * pry
                            sE[sp, b, 2] = te * Es * ez + tm * Ep * prz
                        so[sp, 0], so[sp, 1], so[sp, 2] = px + 1e-4 * sgn * nxv, py + 1e-4 * sgn * nyv, pz + 1e-4 * sgn * nzv
                        sd[sp, 0], sd[sp, 1], sd[sp, 2] = rx_, ry_, rz_
                        sr[sp] = nrf + 1
                        st[sp] = ntr
                        sp += 1
                    if ntr < max_trans and face != -2 and sp < SMAX:
                        a = _coef(tte, mat, ci)
                        c = _coef(ttm, mat, ci)
                        for b in range(B):
                            Es = ex * E[b, 0] + ey * E[b, 1] + ez * E[b, 2]
                            Ep = pix * E[b, 0] + piy * E[b, 1] + piz * E[b, 2]
                            sE[sp, b, 0] = a * Es * ex + c * Ep * pix
                            sE[sp, b, 1] = a * Es * ey + c * Ep * piy
                            sE[sp, b, 2] = a * Es * ez + c * Ep * piz
                        so[sp, 0], so[sp, 1], so[sp, 2] = px - 1e-4 * sgn * nxv, py - 1e-4 * sgn * nyv, pz - 1e-4 * sgn * nzv
                        sd[sp, 0], sd[sp, 1], sd[sp, 2] = dx, dy, dz
                        sr[sp] = nrf
                        st[sp] = ntr + 1
                        sp += 1
        out = np.zeros((B, M))
        for ch in range(n_chunks):
            out += acc[ch]
        return out


def _empty_bvh():
    """A tree with one empty leaf (no triangles)."""
    z3 = np.zeros((1, 3))
    return (z3, z3, np.full(1, -1, np.int64), np.full(1, -1, np.int64), np.zeros(1, np.int64),
            np.full((1, 1), -1, np.int64), z3, z3, z3)


def sbr_gains(tracer, site, surface, fc, precoders=None, rx_antenna=None, samples: int = 2_000_000,
              engine: str = "auto"):
    """Mean path gain ``(B, M)`` of one site on ``surface`` by shoot and
    bounce (see the module notes). ``engine``: ``"numba"``, ``"numpy"`` or
    ``"auto"`` (numba when installed)."""
    tracer.update()
    geo = _surface_geometry(surface, tracer.scene)
    rte, rtm, tte, ttm, absorb = _coefficient_tables(tracer, fc)
    txtab = _tx_table(site, fc, precoders)
    rxtab = _rx_table(rx_antenna, fc)
    use_ground = bool(tracer.use_ground)
    gz = float(tracer.scene.ground_z)
    max_refl = int(tracer.max_depth) if tracer.use_reflection else 0
    max_trans = int(tracer.max_transmissions) if tracer.use_refraction else 0
    tx = np.asarray(site.position, float)
    samples = int(samples)
    lam = wavelength(fc)
    if engine == "auto":
        engine = "numba" if HAVE_NUMBA else "numpy"
    if engine == "numba" and not HAVE_NUMBA:
        raise ImportError("engine='numba' needs numba: pip install propagon[fast]")
    if engine == "numpy":
        acc = _sbr_numpy(tx, (rte, rtm, tte, ttm, absorb, txtab, rxtab), geo, tracer, samples, max_refl, max_trans,
                         use_ground, gz)
    else:
        bvh = tracer.bvh
        if bvh is None:
            from .rtcore import BVH
            bvh = BVH(tracer.tris)
        A = _bvh_arrays(bvh) if bvh.n_triangles else _empty_bvh()
        if geo["mode"] == "plane":
            mode, M = 0, geo["nx"] * geo["ny"]
            pl = (geo["c"], geo["ex"], geo["ey"], geo["n"], float(geo["du"]), float(geo["dv"]), int(geo["nx"]),
                  int(geo["ny"]), float(geo["u0"]), float(geo["v0"]))
            MB = _empty_bvh()
            mnorm, marea = np.zeros((1, 3)), np.ones(1)
        else:
            from .rtcore import BVH
            mode = 1
            mt = geo["tris"]
            M = len(mt)
            nrm = np.cross(mt[:, 1] - mt[:, 0], mt[:, 2] - mt[:, 0])
            marea = 0.5 * np.linalg.norm(nrm, axis=1)
            mnorm = nrm / np.maximum(2 * marea[:, None], 1e-15)
            MB = _bvh_arrays(BVH(mt))
            z3 = np.zeros(3)
            pl = (z3, z3, z3, z3, 1.0, 1.0, 1, 1, 0.0, 0.0)
        fx = tracer.faces
        n_chunks = int(max(1, numba.get_num_threads() * 8))
        acc = _sbr_kernel(tx, samples, n_chunks, txtab, rxtab[None] if rxtab is not None else np.zeros((1, 2, 2, 3), complex),
                          rxtab is not None, rte, rtm, tte, ttm, absorb,
                          np.ascontiguousarray(fx.tri_face), np.ascontiguousarray(fx.normal),
                          np.ascontiguousarray(fx.material.astype(np.int64)), *A,
                          use_ground, gz, max_refl, max_trans, bool(tracer.use_los), mode, *pl, *MB, mnorm, marea, M)
    return acc * lam ** 2 / (4 * np.pi) / samples
