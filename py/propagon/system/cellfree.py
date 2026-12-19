"""User-centric cell-free massive MIMO (Propagon System 1.2, System 2.0 module 2).

Many distributed access points (APs) with a few antennas each serve every
user jointly with the APs that are closest to it. The model, the estimators,
the clustering and the spectral-efficiency expressions follow Demir,
Bjornson and Sanguinetti, "Foundations of User-Centric Cell-Free Massive
MIMO", Foundations and Trends in Signal Processing 14 (2021), arXiv
2108.02541 (equation numbers below are the book's), and Bjornson and
Sanguinetti, "Making Cell-Free Massive MIMO Competitive With MMSE Processing
and Centralized Implementation", IEEE Trans. Wireless Commun. 19 (2020),
arXiv 1903.10611::

    from propagon.system import cellfree_network, CellFreeEvaluation
    net = cellfree_network(n_ap=100, n_ant=4, n_ue=40, seed=1)          # the book's running example
    ev = CellFreeEvaluation(net, n_real=100, seed=2)
    ev.uplink("P-MMSE").mean(), ev.uplink("MR", distributed=True).mean()
    ev.downlink("P-MMSE"), ev.closed_form_mr("ul")

* **Network.** L APs with N-antenna half-wavelength ULAs and K single-antenna
  UEs in a square with wrap-around. Correlated Rayleigh fading h_kl ~
  CN(0, R_kl). Two ways to obtain R_kl: ``model="local-scattering"``, the
  running example of the book (Section 5.3, Table 5.4): channel gain
  -30.5 - 36.7 log10(d / 1 m) dB (eq. 5.42, the 3GPP Urban Micro model, APs
  10 m above the UEs) with 4 dB shadowing correlated over UEs as
  2^(-distance / 9 m) (eq. 5.43) and the Gaussian local scattering model
  (eqs. 2.18-2.19) with angular standard deviations of 15 degrees; or
  ``model="38.901"``: Propagon's TR 38.901 Urban Micro link budget (LOS
  probability, path loss, shadowing, all spatially consistent) with
  R_kl = beta_kl sum_r P_r a(r) a(r)^H / sum_r P_r over the 38.901 rays of
  the link (the LOS ray included with a random phase, so the channel stays
  zero-mean with the 38.901 second moments).
* **Pilots and clusters.** tau_p mutually orthogonal pilots; Algorithm 4.1:
  the first tau_p UEs get pilots 1..tau_p, every further UE the pilot with
  the least pilot interference sum_i beta at its master AP (its strongest);
  then every AP serves, on every pilot, the UE with the largest beta among
  those that use it (and every UE at least by its master AP).
* **Estimation.** MMSE (Corollary 4.1): h_hat = sqrt(eta tau_p) R Psi^-1 y,
  Psi = sum_(i on the pilot) eta_i tau_p R_i + sigma^2 I, error covariance
  C = R - eta tau_p R Psi^-1 R.
* **Uplink.** Centralized (Theorem 5.1): MMSE (5.11), P-MMSE (5.16), P-RZF
  (5.18) or MR combining over the serving APs; distributed (Theorem 5.4):
  local L-MMSE (5.29), LP-MMSE or MR combining and large-scale fading
  decoding weights, optimal (5.30, ``lsfd="opt"``), n-opt (5.41, the
  scalable choice of the book's figures) or none (5.40); cellular: every UE
  served by the strongest AP of its cluster (5.47) alone with L-MMSE
  (Corollary 5.8). tau_u = tau_c - tau_p data samples,
  full power p (eq. 5.54).
* **Downlink.** Centralized (Theorem 6.1): the normalized combining vectors
  as precoders (uplink-downlink duality) with the fractional power
  allocation (7.43) (upsilon = -0.5, kappa = 0.5); distributed (Corollary
  6.3) with the local precoders and (7.47) (upsilon = 0.5).
* **Checks.** For MR the expectations have closed forms (Corollaries 5.6 and
  6.4): :meth:`CellFreeEvaluation.closed_form_mr` returns them and the Monte
  Carlo estimates converge to them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["CellFreeNetwork", "CellFreeEvaluation", "cellfree_network", "local_scattering_R",
           "assign_pilots_and_clusters"]


# --------------------------------------------------------------------------- #
# Spatial correlation
# --------------------------------------------------------------------------- #

def _normal_lattice(n):
    """Deterministic quasi-random pairs of standard normals: a Fibonacci
    lattice in the unit square through the Box-Muller map, (2, n)."""
    g = (1.0 + math.sqrt(5.0)) / 2.0
    i = np.arange(n) + 0.5
    r = np.sqrt(-2.0 * np.log(i / n))
    a = 2.0 * np.pi * ((i / g) % 1.0)
    return np.stack([r * np.cos(a), r * np.sin(a)])


def local_scattering_R(n_ant: int, azimuth, elevation=0.0, asd_az: float = math.radians(15),
                       asd_el: float = math.radians(15), n_quad: int = 41) -> np.ndarray:
    """Spatial correlation (trace N) of a half-wavelength ULA along the y
    axis under the Gaussian local scattering model (book eqs. 2.18-2.19):
    [R]_(m, l) = E{exp(j pi (m - l) sin(phi) cos(theta))} with phi ~ N(azimuth,
    asd_az^2), theta ~ N(elevation, asd_el^2) (radians). ``azimuth`` and
    ``elevation`` may be arrays (broadcast together): the result is then
    (..., N, N).

    The integrand oscillates faster for larger arrays and spreads, at up to
    w = pi (N - 1) max(asd) radians per standard deviation. Up to w = 15
    (16 antennas at 15 degrees) the double integral uses Gauss-Hermite
    quadrature with max(``n_quad``, w^2 / 2 + 10) nodes per angle (exact to
    about 1e-9); above, where that would need thousands of nodes, a
    quasi-Monte Carlo lattice of max(16384, 4 w^2) angle pairs (about 0.005
    absolute accuracy for 100 antennas)."""
    N = int(n_ant)
    az, el = np.broadcast_arrays(np.asarray(azimuth, float), np.asarray(elevation, float))
    shape = az.shape
    az, el = az.reshape(-1), el.reshape(-1)
    d = np.arange(N)
    w = math.pi * max(N - 1, 0) * max(asd_az, asd_el, 0.0)
    if w <= 15.0:
        nq = max(int(n_quad), int(math.ceil(w * w / 2.0)) + 10)
        x, wt = np.polynomial.hermite_e.hermegauss(nq)
        wt = wt / wt.sum()
        xp, wp = (x, wt) if asd_az > 0 else (np.zeros(1), np.ones(1))
        xt, wq = (x, wt) if asd_el > 0 else (np.zeros(1), np.ones(1))
        ww = (wp[:, None] * wq[None, :]).ravel()                          # (P T,)
        dp = (asd_az * xp[:, None] + 0.0 * xt[None, :]).ravel()
        dt = (0.0 * xp[:, None] + asd_el * xt[None, :]).ravel()
    else:
        n = int(max(16384, 4 * w * w))
        dp, dt = _normal_lattice(n)
        dp, dt = asd_az * dp, asd_el * dt
        ww = np.full(n, 1.0 / n)
    col = np.empty((len(az), N), complex)                                 # c[d] = [R]_(m + d, m)
    step = max(1, 2 ** 22 // max(1, N * len(ww)))
    for a in range(0, len(az), step):
        u = np.sin(az[a:a + step, None] + dp[None]) * np.cos(el[a:a + step, None] + dt[None])   # (B, Q)
        col[a:a + step] = np.exp(1j * np.pi * d[None, :, None] * u[:, None, :]) @ ww
    diff = d[:, None] - d[None, :]
    R = np.where(diff >= 0, col[:, np.abs(diff)], np.conj(col[:, np.abs(diff)]))
    return R.reshape(shape + (N, N))


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #

@dataclass
class CellFreeNetwork:
    """A cell-free deployment: AP and UE positions (m), the channel
    statistics ``R`` (K, L, N, N) normalized by the receiver noise power (so
    beta = tr(R) / N is the channel gain over noise), the pilot of every UE,
    the serving APs ``serve`` (K, L) (D_kl = I if True), the master AP of
    every UE and the powers (mW): ``p_ul`` per UE, ``rho_max`` per AP."""

    ap_xy: np.ndarray
    ue_xy: np.ndarray
    R: np.ndarray
    pilot: np.ndarray
    serve: np.ndarray
    master: np.ndarray
    tau_p: int = 10
    tau_c: int = 200
    p_ul: float = 100.0
    rho_max: float = 200.0
    noise_dbm: float = -94.0
    model: str = "local-scattering"
    side: float = 1000.0
    info: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return self.R.shape[0]

    @property
    def L(self) -> int:
        return self.R.shape[1]

    @property
    def N(self) -> int:
        return self.R.shape[2]

    @property
    def gain(self) -> np.ndarray:
        """(K, L) channel gain over noise beta_kl (linear)."""
        return np.real(np.trace(self.R, axis1=2, axis2=3)) / self.N

    def cellular(self) -> "CellFreeNetwork":
        """The same network as a small-cell (cellular) network: every UE is
        served by its master AP alone."""
        s = np.zeros_like(self.serve)
        s[np.arange(self.K), self.master] = True
        return CellFreeNetwork(self.ap_xy, self.ue_xy, self.R, self.pilot, s, self.master, self.tau_p,
                               self.tau_c, self.p_ul, self.rho_max, self.noise_dbm, self.model, self.side,
                               dict(self.info, cellular=True))


def assign_pilots_and_clusters(gain: np.ndarray, tau_p: int):
    """Algorithm 4.1 of the book for the channel gains ``gain`` (K, L):
    returns (pilot (K,), serve (K, L) bool, master (K,)). Every UE is also
    served by its master AP (the book's clustering serves it there unless a
    stronger UE on the same pilot has the same master)."""
    K, L = gain.shape
    master = np.argmax(gain, axis=1)
    pilot = np.zeros(K, int)
    for k in range(K):
        if k < tau_p:
            pilot[k] = k
            continue
        l = master[k]
        load = np.array([gain[:k][pilot[:k] == t, l].sum() for t in range(tau_p)])
        pilot[k] = int(np.argmin(load))
    serve = np.zeros((K, L), bool)
    for l in range(L):
        for t in range(tau_p):
            ks = np.flatnonzero(pilot == t)
            if ks.size:
                serve[ks[np.argmax(gain[ks, l])], l] = True
    serve[np.arange(K), master] = True
    return pilot, serve, master


def _wrap_offsets(side):
    return np.array([(i * side, j * side) for i in (-1, 0, 1) for j in (-1, 0, 1)], float)


def cellfree_network(n_ap: int = 100, n_ant: int = 4, n_ue: int = 40, side: float = 1000.0, tau_p: int = 10,
                     tau_c: int = 200, model: str = "local-scattering", asd_deg: float = 15.0,
                     p_ul_mw: float = 100.0, rho_max_mw: float = 200.0, noise_dbm: float = -94.0,
                     ap_layout: str = "random", fc: float = 2e9, seed: int | None = 0,
                     release: int = 19) -> CellFreeNetwork:
    """A cell-free network in a ``side`` x ``side`` m square with
    wrap-around (see the module docstring). ``model``: ``"local-scattering"``
    (the book's running example) or ``"38.901"`` (Propagon's TR 38.901 UMi
    link budget and rays at ``fc``; outdoor UEs at 1.5 m, APs at 10 m).
    ``ap_layout``: ``"random"`` (uniform) or ``"grid"`` (square grid; needs
    a square ``n_ap``). The defaults are the book's Table 5.4 with L = 100
    and N = 4."""
    rng = np.random.default_rng(seed)
    L, K, N = int(n_ap), int(n_ue), int(n_ant)
    if ap_layout == "grid":
        m = int(round(math.sqrt(L)))
        if m * m != L:
            raise ValueError("a grid needs a square number of APs")
        g = (np.arange(m) + 0.5) * side / m
        ap = np.array([(x, y) for y in g for x in g])
    elif ap_layout == "random":
        ap = rng.uniform(0, side, (L, 2))
    else:
        raise ValueError("ap_layout must be 'random' or 'grid'")
    ue = rng.uniform(0, side, (K, 2))
    off = _wrap_offsets(side)
    img = ap[None, :, None, :] + off[None, None]                       # (1, L, 9, 2)
    dd = np.linalg.norm(img - ue[:, None, None, :], axis=-1)           # (K, L, 9)
    j = np.argmin(dd, axis=2)
    vec = ue[:, None, :] - (ap[None] + off[j])                          # AP -> UE (K, L, 2)
    d2 = np.linalg.norm(vec, axis=-1)
    noise_mw = 10 ** (noise_dbm / 10)
    R = np.zeros((K, L, N, N), complex)
    info = dict(model=model, asd_deg=asd_deg, ap_layout=ap_layout, n_ap=L, n_ant=N, n_ue=K)
    if model == "local-scattering":
        d3 = np.sqrt(d2 ** 2 + 10.0 ** 2)
        # shadowing (5.43): independent over APs, correlated over UEs as 16 * 2^(-delta / 9 m)
        du = np.linalg.norm(ue[:, None] - ue[None], axis=-1)
        Cs = 16.0 * 2.0 ** (-du / 9.0)
        Ls = np.linalg.cholesky(Cs + 1e-9 * np.eye(K))
        F = Ls @ rng.standard_normal((K, L))
        beta_db = -30.5 - 36.7 * np.log10(d3) + F
        gain = 10 ** (beta_db / 10) / noise_mw
        az = np.arctan2(vec[..., 1], vec[..., 0])
        el = -np.arctan2(10.0, d2)
        a = math.radians(asd_deg)
        R = gain[..., None, None] * local_scattering_R(N, az, el, a, a)
        info["channel"] = "book eq. 5.42-5.43, Gaussian local scattering (2.18-2.19)"
    elif model == "38.901":
        R, gain = _r_38901(ap, ue, side, N, fc, noise_mw, rng, release)
        info["channel"] = f"TR 38.901 UMi-Street Canyon at {fc / 1e9:g} GHz (Propagon link budget and rays)"
    else:
        raise ValueError("model must be 'local-scattering' or '38.901'")
    pilot, serve, master = assign_pilots_and_clusters(np.real(np.trace(R, axis1=2, axis2=3)) / N, tau_p)
    info["mean_serving_aps"] = float(serve.sum(1).mean())
    return CellFreeNetwork(ap, ue, R, pilot, serve, master, int(tau_p), int(tau_c), float(p_ul_mw),
                           float(rho_max_mw), float(noise_dbm), model, float(side), info)


def _r_38901(ap, ue, side, N, fc, noise_mw, rng, release):
    """R_kl from Propagon's TR 38.901 UMi-Street Canyon link budget (LOS and
    shadowing from spatially consistent random fields) and the rays of every
    link (V-polarized isotropic elements, ULA along y at every AP)."""
    from .budget import link_budget
    from .fading import site_rays
    from .network import Cell, DropRule, Network, UEs
    L, K = len(ap), len(ue)
    cells = [Cell(position=(float(x), float(y), 10.0), site=i, power_dbm=23.0, fc=fc, bandwidth=20e6,
                  scenario="UMi", layer="micro") for i, (x, y) in enumerate(ap)]
    net = Network(cells=cells, area=("rect", (0.0, float(side)), (0.0, float(side))), wrap=_wrap_offsets(side),
                  ue_rule=DropRule(indoor=0.0, min_distance=0.0, floors=(1, 1)))
    z = np.zeros(K)
    ues = UEs(np.c_[ue, np.full(K, 1.5)], z.astype(bool), z.astype(bool), z.astype(bool), z, np.ones(K, int))
    lb = link_budget(net, ues, release=release, association="coupling", rng=rng, spatial_consistency=True)
    g_db = lb.coupling_db - lb.antenna_gain_db - lb.ues.antenna_gain_db                 # (K, L) no antennas
    gain = 10 ** (g_db / 10) / noise_mw
    geo = net.geometry(ues.position)
    cache = {}
    R = np.zeros((K, L, N, N), complex)
    m = np.arange(N)
    for k in range(K):
        for l in range(L):
            r = site_rays(lb, k, l, rng, release, geo, cache)
            P = np.abs(r.pol[:, 0, 0]) ** 2                                              # V to V
            a = np.exp(1j * np.pi * m[None, :] * r.d_tx[:, 1][:, None])                 # (R, N), axis y
            Rk = (a.T * P) @ np.conj(a) / max(P.sum(), 1e-30)
            R[k, l] = gain[k, l] * Rk
    return R, gain


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def _sqrtm_psd(A):
    w, V = np.linalg.eigh(A)
    return (V * np.sqrt(np.maximum(w, 0.0))[..., None, :]) @ np.conj(np.swapaxes(V, -1, -2))


class CellFreeEvaluation:
    """Monte Carlo evaluation of a :class:`CellFreeNetwork` over ``n_real``
    channel realizations: true channels ``H`` (n, K, L, N), MMSE estimates
    ``Hhat`` and the error covariances ``C`` (K, L, N, N). Methods return the
    spectral efficiency (bit/s/Hz) of every UE."""

    CENTRAL = ("MMSE", "P-MMSE", "P-RZF", "MR")
    LOCAL = ("L-MMSE", "LP-MMSE", "MR")

    def __init__(self, net: CellFreeNetwork, n_real: int = 100, seed: int | None = 0):
        self.net = net
        rng = np.random.default_rng(seed)
        K, L, N = net.K, net.L, net.N
        tp, p = net.tau_p, net.p_ul
        self.n = int(n_real)
        Rh = _sqrtm_psd(net.R)                                                        # (K, L, N, N)
        z = (rng.standard_normal((self.n, K, L, N)) + 1j * rng.standard_normal((self.n, K, L, N))) / math.sqrt(2)
        H = np.einsum("klmn,skln->sklm", Rh, z)
        noise = (rng.standard_normal((self.n, L, N, tp)) + 1j * rng.standard_normal((self.n, L, N, tp))) / math.sqrt(2)
        Hhat = np.zeros_like(H)
        C = np.zeros_like(net.R)
        self.Psi_inv = np.zeros((tp, L, N, N), complex)
        for t in range(tp):
            ks = np.flatnonzero(net.pilot == t)
            if not ks.size:
                continue
            Psi = tp * p * net.R[ks].sum(0) + np.eye(N)                                 # (L, N, N)
            Pinv = np.linalg.inv(Psi)
            self.Psi_inv[t] = Pinv
            # received pilot after despreading: y_tl = sum sqrt(p tau_p) h_il + n_tl (n ~ CN(0, I))
            y = math.sqrt(p * tp) * H[:, ks].sum(1) + noise[:, :, :, t]                 # (n, L, N)
            for k in ks:
                RP = net.R[k] @ Pinv                                                     # (L, N, N)
                Hhat[:, k] = math.sqrt(p * tp) * np.einsum("lmn,sln->slm", RP, y)
                C[k] = net.R[k] - p * tp * RP @ net.R[k]
        self.H, self.Hhat, self.C = H, Hhat, C
        self.tau_u = net.tau_c - net.tau_p
        self._v = {}

    # -- helpers -------------------------------------------------------------- #
    @property
    def prelog(self) -> float:
        return self.tau_u / self.net.tau_c

    def nmse(self) -> np.ndarray:
        """(K, L) normalized MSE tr(C_kl) / tr(R_kl) of the estimates."""
        tr = lambda A: np.real(np.trace(A, axis1=-2, axis2=-1))
        return tr(self.C) / np.maximum(tr(self.net.R), 1e-300)

    def _sets(self):
        net = self.net
        S = [np.flatnonzero((net.serve & net.serve[k][None]).any(1)) for k in range(net.K)]   # S_k (5.15)
        D = [np.flatnonzero(net.serve[:, l]) for l in range(net.L)]                          # D_l
        return S, D

    # -- centralized combining ------------------------------------------------ #
    def _central_v(self, scheme):
        """Combining vectors over the serving APs of every UE: list of
        (n, |M_k| N) arrays (zero outside the serving APs is implied)."""
        if scheme in self._v:
            return self._v[scheme]
        net, p = self.net, self.net.p_ul
        K, N = net.K, net.N
        S, _ = self._sets()
        out = []
        for k in range(K):
            ap = np.flatnonzero(net.serve[k])
            hk = self.Hhat[:, k, ap].reshape(self.n, -1)                                 # (n, MN)
            if scheme == "MR":
                out.append(hk)
                continue
            users = np.arange(K) if scheme == "MMSE" else S[k]
            Hs = self.Hhat[:, users][:, :, ap].reshape(self.n, len(users), -1)          # (n, |S|, MN)
            A = p * np.matmul(np.swapaxes(Hs, 1, 2), np.conj(Hs))                       # sum_i h_i h_i^H
            if scheme in ("MMSE", "P-MMSE"):
                Z = np.zeros((len(ap) * N, len(ap) * N), complex)
                Csum = p * net_c_sum(self.C, users, ap)
                for j in range(len(ap)):
                    Z[j * N:(j + 1) * N, j * N:(j + 1) * N] = Csum[j]
                A = A + Z[None]
            elif scheme != "P-RZF":
                raise ValueError(f"unknown centralized scheme {scheme!r}; choose from {self.CENTRAL}")
            A = A + np.eye(len(ap) * N)[None]
            out.append(p * np.linalg.solve(A, hk[..., None])[..., 0])
        self._v[scheme] = out
        return out

    def uplink(self, scheme: str = "P-MMSE", distributed: bool = False, lsfd: str = "opt") -> np.ndarray:
        """(K,) uplink SE. Centralized (Theorem 5.1) with ``scheme`` in
        MMSE / P-MMSE / P-RZF / MR, or ``distributed=True`` (Theorem 5.4)
        with L-MMSE / LP-MMSE / MR and the large-scale fading decoding
        weights ``lsfd``: ``"opt"`` (5.30), ``"n-opt"`` (5.41, scalable) or
        ``"none"`` (5.40)."""
        if distributed:
            return self._uplink_distributed(scheme, lsfd)
        net, p = self.net, self.net.p_ul
        K, N = net.K, net.N
        V = self._central_v(scheme)
        se = np.zeros(K)
        for k in range(K):
            ap = np.flatnonzero(net.serve[k])
            v = V[k]                                                                      # (n, MN)
            Hs = self.Hhat[:, :, ap].reshape(self.n, K, -1)                              # (n, K, MN)
            b = np.einsum("sm,sim->si", np.conj(v), Hs)                                   # v^H h_hat_i
            sig = p * np.abs(b[:, k]) ** 2
            intf = p * (np.abs(b) ** 2).sum(1) - sig
            Csum = p * net_c_sum(self.C, np.arange(K), ap)                                # (|M|, N, N)
            vb = v.reshape(self.n, len(ap), N)
            err = np.real(np.einsum("sjm,jmn,sjn->s", np.conj(vb), Csum, vb))
            nz = (np.abs(v) ** 2).sum(1)
            se[k] = self.prelog * np.mean(np.log2(1 + sig / (intf + err + nz)))
        return se

    # -- distributed combining ------------------------------------------------ #
    def _local_v(self, scheme):
        """Local combining vectors v_kl (n, K, L, N), zero where AP l does
        not serve UE k."""
        key = "local-" + scheme
        if key in self._v:
            return self._v[key]
        net, p = self.net, self.net.p_ul
        K, L, N = net.K, net.L, net.N
        _, D = self._sets()
        V = np.zeros_like(self.Hhat)
        for l in range(L):
            ks = D[l]
            if not ks.size:
                continue
            hk = self.Hhat[:, ks, l]                                                      # (n, |D|, N)
            if scheme == "MR":
                V[:, ks, l] = hk
                continue
            users = np.arange(K) if scheme == "L-MMSE" else ks
            if scheme not in ("L-MMSE", "LP-MMSE"):
                raise ValueError(f"unknown local scheme {scheme!r}; choose from {self.LOCAL}")
            Hs = self.Hhat[:, users, l]                                                   # (n, U, N)
            A = p * (np.einsum("sim,sin->smn", Hs, np.conj(Hs)) + self.C[users, l].sum(0)[None]) + np.eye(N)
            V[:, ks, l] = p * np.swapaxes(np.linalg.solve(A, np.swapaxes(hk, 1, 2)), 1, 2)
        self._v[key] = V
        return V

    def _lsfd_sinr(self, V, lsfd="opt"):
        """Effective SINR (5.26) of every UE over its serving APs, the
        expectations by Monte Carlo: E{g_kk}, sum_i p E{g_ki g_ki^H} and F_k.
        ``lsfd``: ``"opt"`` (5.30)-(5.31), ``"n-opt"`` (5.41: only the UEs
        S_k that share a serving AP with UE k in the weights) or ``"none"``
        (equal weights, (5.40))."""
        if lsfd not in ("opt", "n-opt", "none"):
            raise ValueError("lsfd must be 'opt', 'n-opt' or 'none'")
        net, p = self.net, self.net.p_ul
        K = net.K
        S, _ = self._sets()
        sinr = np.zeros(K)
        for k in range(K):
            ap = np.flatnonzero(net.serve[k])
            g = np.einsum("slm,silm->sil", np.conj(V[:, k, ap]), self.H[:, :, ap])       # (n, K, |M|)
            e = g[:, k].mean(0)
            F = np.diag((np.abs(V[:, k, ap]) ** 2).sum(-1).mean(0))                      # noise, sigma^2 = 1
            G = g.reshape(-1, len(ap))
            B = p * (G.T @ np.conj(G)) / self.n - p * np.outer(e, np.conj(e)) + F
            if lsfd == "opt":
                sinr[k] = p * np.real(np.conj(e) @ np.linalg.solve(B, e))
                continue
            if lsfd == "n-opt":
                gs = g[:, S[k]].reshape(-1, len(ap))
                a = np.linalg.solve(p * (gs.T @ np.conj(gs)) / self.n + F, e)
            else:
                a = np.ones(len(ap), complex)
            sinr[k] = p * np.abs(np.conj(a) @ e) ** 2 / np.real(np.conj(a) @ B @ a)
        return sinr

    def _uplink_distributed(self, scheme, lsfd="opt"):
        return self.prelog * np.log2(1 + self._lsfd_sinr(self._local_v(scheme), lsfd))

    def cellular_uplink(self, ap: np.ndarray | None = None) -> np.ndarray:
        """(K,) uplink SE of the small-cell network on the same APs
        (Corollary 5.8 with L-MMSE combining, (5.46)): UE k is served by AP
        ``ap[k]`` alone, by default its master AP, the strongest one (5.47)."""
        net, p = self.net, self.net.p_ul
        K = net.K
        ap = net.master if ap is None else np.asarray(ap, int)
        se = np.zeros(K)
        Call = self.C.sum(0)                                                              # (L, N, N)
        for l in np.unique(ap):
            ks = np.flatnonzero(ap == l)
            Hl = self.Hhat[:, :, l]                                                       # (n, K, N)
            A = p * (np.matmul(np.swapaxes(Hl, 1, 2), np.conj(Hl)) + Call[l][None]) + np.eye(net.N)
            # SINR_kl = p h_k^H (A - p h_k h_k^H)^-1 h_k = x / (1 - x), x = p h_k^H A^-1 h_k
            X = np.linalg.solve(A, np.swapaxes(Hl[:, ks], 1, 2))                           # (n, N, |ks|)
            x = p * np.real(np.einsum("skm,smk->sk", np.conj(Hl[:, ks]), X))
            se[ks] = self.prelog * np.mean(np.log2(1 + x / np.maximum(1 - x, 1e-12)), axis=0)
        return se

    # -- downlink ------------------------------------------------------------- #
    def _fpa_central(self, Wbar_parts, upsilon=-0.5, kappa=0.5):
        """(7.43): rho_k from the total serving gains and omega_k."""
        net = self.net
        g = net.gain
        tot = np.array([g[k, net.serve[k]].sum() for k in range(net.K)])
        omega = np.array([w.max() for w in Wbar_parts])                                 # max_l E||w_kl||^2
        num = tot ** upsilon * omega ** (-kappa)
        rho = np.zeros(net.K)
        for k in range(net.K):
            den = max((tot[net.serve[:, l]] ** upsilon * omega[net.serve[:, l]] ** (1 - kappa)).sum()
                      for l in np.flatnonzero(net.serve[k]))
            rho[k] = net.rho_max * num[k] / den
        return rho

    def downlink(self, scheme: str = "P-MMSE", distributed: bool = False, power: str = "fpa",
                 upsilon: float | None = None, kappa: float = 0.5) -> np.ndarray:
        """(K,) downlink SE. Centralized (Theorem 6.1): precoders = the
        normalized centralized combining vectors of ``scheme``; ``power``
        ``"fpa"`` ((7.43), upsilon -0.5, kappa 0.5) or ``"equal"`` (rho_max /
        tau_p per UE, which meets every AP's budget). Distributed (Corollary
        6.3): local precoders of ``scheme`` (L-MMSE / LP-MMSE / MR) with
        (7.47) (upsilon 0.5) or equal power per AP."""
        net = self.net
        K, L, N = net.K, net.L, net.N
        if distributed:
            return self._downlink_distributed(scheme, power, 0.5 if upsilon is None else upsilon)
        V = self._central_v(scheme)
        Wn, parts = [], []
        for k in range(K):
            ap = np.flatnonzero(net.serve[k])
            e = (np.abs(V[k]) ** 2).sum(1).mean()
            w = V[k] / math.sqrt(max(e, 1e-300))                                        # E||w||^2 = 1
            Wn.append(w)
            parts.append((np.abs(w.reshape(self.n, len(ap), N)) ** 2).sum(-1).mean(0))
        if power == "fpa":
            rho = self._fpa_central(parts, -0.5 if upsilon is None else upsilon, kappa)
        elif power == "equal":
            rho = np.full(K, net.rho_max / net.tau_p)
        else:
            raise ValueError("power must be 'fpa' or 'equal'")
        # b[s, k, i] = h_k^H D_i w_i
        b = np.zeros((self.n, K, K), complex)
        for i in range(K):
            ap = np.flatnonzero(net.serve[i])
            Hs = self.H[:, :, ap].reshape(self.n, K, -1)
            b[:, :, i] = np.einsum("skm,sm->sk", np.conj(Hs), Wn[i])
        Eb = b.mean(0)
        E2 = (np.abs(b) ** 2).mean(0)
        sig = rho * np.abs(np.diag(Eb)) ** 2
        den = (E2 * rho[None, :]).sum(1) - sig + 1.0
        self.rho_dl = rho
        return self.prelog_dl * np.log2(1 + sig / den)

    @property
    def prelog_dl(self) -> float:
        """tau_d / tau_c with all non-pilot samples in the downlink."""
        return self.tau_u / self.net.tau_c

    def _downlink_distributed(self, scheme, power, upsilon):
        net = self.net
        K, L, N = net.K, net.L, net.N
        V = self._local_v(scheme)                                                         # (n, K, L, N)
        e = (np.abs(V) ** 2).sum(-1).mean(0)                                              # (K, L)
        if power == "fpa":
            g = np.where(net.serve, net.gain, 0.0) ** upsilon
            g = np.where(net.serve, g, 0.0)
            rho = net.rho_max * g / np.maximum(g.sum(0, keepdims=True), 1e-300)
        elif power == "equal":
            rho = np.where(net.serve, net.rho_max / np.maximum(net.serve.sum(0, keepdims=True), 1), 0.0)
        else:
            raise ValueError("power must be 'fpa' or 'equal'")
        scale = np.sqrt(rho / np.maximum(e, 1e-300))                                       # (K, L)
        W = V * scale[None, :, :, None]
        # c[s, k, i] = sum_l h_kl^H w_il
        c = np.matmul(np.conj(self.H).reshape(self.n, K, -1), np.swapaxes(W.reshape(self.n, K, -1), 1, 2))
        Ec = c.mean(0)
        E2 = (np.abs(c) ** 2).mean(0)
        sig = np.abs(np.diag(Ec)) ** 2
        den = E2.sum(1) - sig + 1.0
        self.rho_dl_local = rho
        return self.prelog_dl * np.log2(1 + sig / den)

    # -- closed forms for MR ---------------------------------------------------- #
    def closed_form_mr(self, link: str = "ul", power: str = "fpa", upsilon: float | None = None) -> np.ndarray:
        """(K,) SE of distributed MR in closed form: uplink with the optimal
        LSFD weights (Corollary 5.6 in Theorem 5.4) or downlink with the
        powers of :meth:`downlink` (Corollary 6.4 in Corollary 6.3)."""
        net, p, tp = self.net, self.net.p_ul, self.net.tau_p
        K, L = net.K, net.L
        Pinv = self.Psi_inv[net.pilot]                                                    # (K, L, N, N)
        D = net.serve.astype(float)
        R = net.R
        # T1[k, i, l] = tr(R_il Psi_kl^-1 R_kl) (pilot of k), T2[k, i, l] = tr(R_il R_kl Psi^-1 R_kl)
        RPR = np.einsum("klmn,klno->klmo", np.einsum("klmn,klno->klmo", R, Pinv), R)     # R_k Psi^-1 R_k
        same = net.pilot[:, None] == net.pilot[None, :]
        T1 = np.einsum("ilmn,klnm->kil", R, np.einsum("klmn,klno->klmo", Pinv, R))       # tr(R_i Psi^-1 R_k)
        T2 = np.real(np.einsum("ilmn,klnm->kil", R, RPR))
        if link == "ul":
            Eg = np.where(same[:, :, None], p * tp * T1 * D[:, None, :], 0.0)             # sqrt(p p) tau_p tr(...)
            sinr = np.zeros(K)
            for k in range(K):
                ap = np.flatnonzero(net.serve[k])
                e = Eg[k, k, ap]
                B = np.zeros((len(ap), len(ap)), complex)
                for i in range(K):
                    m = Eg[k, i, ap]
                    Bi = np.outer(m, np.conj(m))
                    Bi[np.diag_indices(len(ap))] = p * tp * T2[k, i, ap] + (np.abs(m) ** 2)
                    B += p * Bi
                F = p * tp * np.real(np.einsum("lmm->l", RPR[k, ap]))                         # sigma^2 = 1
                B += np.diag(F) - p * np.outer(e, np.conj(e))
                sinr[k] = p * np.real(np.conj(e) @ np.linalg.solve(B, e))
            return self.prelog * np.log2(1 + sinr)
        if link != "dl":
            raise ValueError("link must be 'ul' or 'dl'")
        trRPR = np.real(np.einsum("klmm->kl", RPR))                                        # tr(R Psi^-1 R) (K, L)
        if power == "fpa":
            ups = 0.5 if upsilon is None else upsilon
            g = np.where(net.serve, net.gain ** ups, 0.0)
            rho = net.rho_max * g / np.maximum(g.sum(0, keepdims=True), 1e-300)
        else:
            rho = np.where(net.serve, net.rho_max / np.maximum(net.serve.sum(0, keepdims=True), 1), 0.0)
        den_w = np.maximum(trRPR, 1e-300)                                                  # E||w_bar||^2 / (p tau_p)
        # E{h_kl^H w_kl} = sqrt(rho_kl p tau_p tr(R Psi^-1 R)) for served links
        sig = (np.sqrt(rho * p * tp * trRPR) * D).sum(1) ** 2
        tot = np.zeros(K)
        for k in range(K):
            # E|sum_l h_kl^H w_il|^2 = sum_l rho_il tr(R_kl R_il Psi_il^-1 R_il) / tr(R_il Psi^-1 R_il)
            #                        + [i in P_k] |sum_l sqrt(rho_il p tau_p) tr(R_il Psi^-1 R_kl) / sqrt(tr(...))|^2
            T2ik = np.real(np.einsum("lmn,ilnm->il", R[k], RPR))                           # tr(R_kl R_il Psi^-1 R_il)
            v = (rho * D * T2ik / den_w).sum(1)                                            # (K,) over i
            m = np.sqrt(rho * p * tp) * D * T1[:, k, :] / np.sqrt(den_w)                   # [i, l] (pilot of i)
            co = np.abs(m.sum(1)) ** 2 * same[k]
            tot[k] = (v + co).sum()
        return self.prelog_dl * np.log2(1 + sig / (tot - sig + 1.0))


def net_c_sum(C, users, ap):
    """sum over ``users`` of the error covariances at the APs ``ap``: (|ap|, N, N)."""
    return C[users][:, ap].sum(0)
