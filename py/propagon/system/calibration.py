"""System-level checks against published calibration results.

:func:`calibrate_layout` runs a TR 38.901 Table 7.8-1 layout preset through
:func:`~propagon.system.link_budget` and compares the coupling loss and
geometry CDFs (5 to 95 percentiles) with the averages of the 3GPP companies
in the original 38.901 calibration campaign (R1-165974 / R1-165975 /
R1-1700990, bundled with Propagon as ``data/calibration_38901.json``).
"""
from __future__ import annotations

import numpy as np

from ..calibration import reference
from .budget import link_budget
from ..antenna import AntennaArray
from .network import Network

PERCENTILES = np.arange(5, 100, 5)


def reference_cdf(scenario: str, fc_ghz: float, metric: str):
    """3GPP average percentiles (5..95) of ``"coupling_loss"`` (dB, as a gain,
    i.e. negative) or ``"geometry"`` (dB); ``None`` if not published."""
    return reference(scenario, fc_ghz, metric, release=18)


def calibrate_layout(scenario: str = "UMa", fc: float = 6e9, drops: int = 4, ues_per_cell: int = 10,
                     seed: int = 0, release: int = 18) -> dict:
    """Coupling loss and geometry of ``Network.preset("38.901-<scenario>")``
    over ``drops`` independent drops, with the 3GPP references.

    Association follows the calibration ("based on path loss considering the
    LOS angle"), so it uses the coupling loss. ``release=18`` uses the UMa /
    UMi tables the campaign was run with."""
    net = Network.preset(f"38.901-{scenario}", fc=fc)
    rng = np.random.default_rng(seed)
    cl, geo, sinr, los = [], [], [], []
    for _ in range(drops):
        ues = net.drop_ues(ues_per_cell, rng=rng)
        lb = link_budget(net, ues, release=release, association="coupling", rng=rng)
        cl.append(lb.coupling_serving_db)
        geo.append(lb.geometry_db)
        sinr.append(lb.sinr_db())
        los.append(lb.los_serving & ~ues.indoor)
    cl, geo, sinr = np.concatenate(cl), np.concatenate(geo), np.concatenate(sinr)
    f = fc / 1e9
    out = dict(scenario=scenario, fc_ghz=f, n=len(cl), percentiles=PERCENTILES.tolist(),
               los_share=float(np.mean(np.concatenate(los))))
    for name, v in (("coupling_loss", cl), ("geometry", geo), ("sinr", sinr)):
        p = np.percentile(v, PERCENTILES)
        ref = reference_cdf(scenario, f, name) if name != "sinr" else None
        out[name] = dict(propagon=p, ref=ref,
                         median_error_db=None if ref is None else float(p[9] - ref[9]),
                         max_error_db=None if ref is None else float(np.max(np.abs(p - ref))))
    return out


# --------------------------------------------------------------------------- #
# Full calibration with fast fading (TR 38.901 Table 7.8-2, BS config 1)
# --------------------------------------------------------------------------- #

def config1_bs_array(fc: float, tilt_zenith_deg: float = 102.0):
    """TR 38.901 Table 7.8-2 BS antenna config 1: (M, N, P, Mg, Ng) = (4, 4, 2,
    1, 2), dH = dV = 0.5 wavelength, panel spacing 2.5 wavelengths, +/-45 degree
    elements; the 16 elements of each polarization and panel feed one port
    (4 ports: panel 1 +45, panel 1 -45, panel 2 +45, panel 2 -45) with a
    vertical DFT weight for the electrical tilt and no panning."""
    from ..arrayant import generate
    M, N, P, Ng = 4, 4, 2, 2
    arr = generate("3gpp-mmw", M=M, N=N, Mg=1, Ng=Ng, pol=3, dgh=2.5, fc=fc)
    W = np.zeros((arr.n_elements, Ng * P), complex)
    down = np.deg2rad(tilt_zenith_deg - 90.0)
    e = 0
    for ng in range(Ng):
        for n in range(N):
            for m in range(M):
                for k in range(P):
                    W[e, ng * P + k] = np.exp(-1j * 2 * np.pi * m * 0.5 * np.sin(down)) / np.sqrt(M * N)
                    e += 1
    arr.coupling = W
    return arr


def calibrate_full(scenario: str = "UMa", fc: float = 6e9, n_ue: int = 300, n_sites: int = 7,
                   seed: int = 0, release: int = 18, drops: int = 1, n_prb: int | None = None,
                   keep: bool = False) -> dict:
    """Coupling loss and wideband SIR with fast fading (TR 38.901 Table 7.8-2,
    BS config 1, UT (1, 1, 2) isotropic, orientation (U[0, 360], 90, 0))
    compared with the 3GPP company averages.

    Coupling loss is the serving cell's wideband channel gain of port 0 per
    UT element (the mean over the two elements, like RSRP, which is defined
    per receiver branch); the SIR is the serving power over the
    interference, both summed over ports and UT elements, without noise.
    Serving cell: largest port-0 wideband power (RSRP from port 0). Explicit
    fading for the ``n_sites`` strongest sites of every user; the remaining
    cells add their large-scale power. ``drops`` independent drops of
    ``n_ue`` users are pooled. ``keep``: also return the per-user values
    (``values``), the serving cells (``serving``) and the last drop's
    :class:`NetworkChannel` (``channel``)."""
    from .budget import link_budget
    from .fading import NetworkChannel
    rng = np.random.default_rng(seed)
    net = Network.preset(f"38.901-{scenario}", fc=fc)
    tilt = 110.0 if scenario == "InH" else 102.0
    arr = config1_bs_array(fc, tilt)
    for c in net.cells:
        c.antenna = arr
    per_cell = max(1, int(round(n_ue / net.n_cells)))
    ue_arr = AntennaArray(1, 1, "X", "omni", fc=fc)
    n_ports = arr.n_ports
    p_tx = np.array([c.power_dbm for c in net.cells])
    cl, sir, srv = [], [], []
    for _ in range(drops):
        ues = net.drop_ues(per_cell, rng=rng)
        lb = link_budget(net, ues, release=release, association="coupling", rng=rng)
        U = len(ues)
        ori = np.c_[rng.uniform(0, 360, U), np.full(U, 90.0), np.zeros(U)]
        ch = NetworkChannel(lb, n_sites=n_sites, ue_antenna=ue_arr, ue_orientation=ori,
                            scs=15e3 if fc < 10e9 else 60e3, n_prb=n_prb,
                            seed=int(rng.integers(1 << 31)), release=release)
        H = ch.response(0.0)
        resid = 10 ** (ch.residual_dbm() / 10) * n_ports      # large-scale, all ports (equal port gains)
        for u in range(U):
            h = H[u]                                           # (L, K, Nr, Nt)
            p0 = (np.abs(h[..., 0]) ** 2).mean(-1).mean(-1)    # port 0, mean over UT elements and RBs
            pall = (np.abs(h) ** 2).sum((-1, -2)).mean(-1)     # all ports and UT elements
            cells = ch.links[u]
            pw = 10 ** (p_tx[cells] / 10) / n_ports
            k = int(np.argmax(p0 * pw))
            srv.append(int(cells[k]))
            cl.append(10 * np.log10(p0[k]))
            s = pall[k] * pw[k]
            i = (pall * pw).sum() - s + resid[u] / n_ports
            sir.append(10 * np.log10(s / i))
    cl, sir = np.array(cl), np.array(sir)
    U = len(cl)
    f = fc / 1e9
    out = dict(scenario=scenario, fc_ghz=f, n=U, percentiles=PERCENTILES.tolist())
    for name, v, key in (("coupling_loss", cl, "coupling_loss_full"), ("sir", sir, "sinr_full")):
        p = np.percentile(v, PERCENTILES)
        ref = reference(scenario, f, key, release=18)
        out[name] = dict(propagon=p, ref=ref,
                         median_error_db=None if ref is None else float(p[9] - ref[9]),
                         max_error_db=None if ref is None else float(np.max(np.abs(p - ref))))
    if keep:
        out["values"] = dict(coupling_loss=cl, sir=sir)
        out["serving"] = np.array(srv[len(srv) - len(ch.lb.ues):])          # last drop
        out["channel"] = ch
    return out
