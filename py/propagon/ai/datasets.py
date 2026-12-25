"""Datasets for the AI/ML use cases of 3GPP TR 38.843 (V19.0.0).

Three generators follow the evaluation assumptions of TR 38.843:

* :func:`csi_dataset`: CSI feedback (compression and prediction),
  Table 6.2.1-1: Dense Urban macro (UMa, ISD 200 m, BS 25 m), 2 GHz, 10 MHz
  at 15 kHz, 32 or 16 gNB ports from (8, 8, 2) or (8, 4, 2) elements with
  (dH, dV) = (0.5, 0.8) wavelengths, 4 or 2 UE antennas; 80 % indoor UEs at
  3 km/h and 20 % outdoor at 30 km/h for compression, outdoor UEs at a chosen
  speed with CSI every 5 ms for prediction.
* :func:`beam_dataset`: beam management, Table 6.3.1-1: 30 GHz, 80 MHz at
  120 kHz, UMa with ISD 200 m, gNB panel (4, 8, 2) with 32 or 64 DFT beams,
  UE with two (1, 4, 2) panels (left, right) and 4 or 8 beams per panel,
  40 dBm, UE noise figure 10 dB, geometry-based cell association; spatial
  (static UEs) or temporal (UE trajectories, Clause 6.3.1 Option 1, 2 or 3).
* :func:`positioning_dataset`: positioning, Table 6.4.1-1 (with TR 38.857
  Table 6-1 for carrier, bandwidth and UE antennas): InF-DH hall 120 x 60 m
  (or 300 x 150 m), 18 gNBs on a square lattice at 8 m, clutter
  {60 %, 6 m, 2 m}, absolute time of arrival (TR 38.901 Clause 7.6.9);
  channel impulse responses per TRP with the true position as label.

Choices the tables leave to the evaluator (beam grids, association rule,
element patterns where TR 38.802 patterns are named) are Propagon's own and
are stored in each dataset's ``meta``.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field

import numpy as np

from .. import backend as _backend
from ..antenna import AntennaArray
from ..layout import Receiver, Track, Transmitter, drop_in_hexagon
from ..simulation import Simulation

C = 299_792_458.0
SECTOR_BEARINGS = (30.0, 150.0, 270.0)


# --------------------------------------------------------------------------- #
# Dataset container
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    """Arrays with one sample per row (first axis) plus metadata.

    ``data`` maps names to arrays; ``meta`` holds the configuration, the
    3GPP references and the Propagon version, so a file is self-describing."""

    kind: str
    data: dict
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(next(iter(self.data.values()))) if self.data else 0

    def __getitem__(self, key):
        return self.data[key]

    def keys(self):
        return self.data.keys()

    def subset(self, idx) -> "Dataset":
        idx = np.asarray(idx)
        return Dataset(self.kind, {k: v[idx] for k, v in self.data.items()}, dict(self.meta))

    def split(self, test: float = 0.2, seed: int = 0):
        """Random (train, test) split by sample."""
        n = len(self)
        perm = np.random.default_rng(seed).permutation(n)
        k = int(round(n * (1 - test)))
        return self.subset(np.sort(perm[:k])), self.subset(np.sort(perm[k:]))

    def save(self, path) -> str:
        """Write a compressed ``.npz`` (metadata as JSON inside)."""
        path = str(path)
        if not path.endswith(".npz"):
            path += ".npz"
        np.savez_compressed(path, __kind__=np.array(self.kind),
                            __meta__=np.array(json.dumps(self.meta, default=_json_default)),
                            **self.data)
        return path

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, __kind__=np.array(self.kind),
                            __meta__=np.array(json.dumps(self.meta, default=_json_default)),
                            **self.data)
        return buf.getvalue()

    def to_torch(self, inputs, target=None):
        """A ``torch.utils.data.TensorDataset`` of the named arrays. Complex
        arrays become real tensors with a trailing (real, imag) axis."""
        import torch
        names = [inputs] if isinstance(inputs, str) else list(inputs)
        if target is not None:
            names.append(target)
        ts = []
        for n in names:
            a = np.asarray(self.data[n])
            if np.iscomplexobj(a):
                a = np.stack([a.real, a.imag], -1).astype(np.float32)
            elif a.dtype.kind == "f":
                a = a.astype(np.float32)
            ts.append(torch.as_tensor(a))
        return torch.utils.data.TensorDataset(*ts)

    def summary(self) -> str:
        lines = [f"{self.kind} dataset, {len(self)} samples"]
        for k, v in self.data.items():
            lines.append(f"  {k}: {tuple(v.shape)} {v.dtype}")
        return "\n".join(lines)


def load_dataset(path) -> Dataset:
    """Read a dataset written by :meth:`Dataset.save`."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files if not k.startswith("__")}
        return Dataset(str(z["__kind__"]), data, json.loads(str(z["__meta__"])))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _meta(kind, refs, **cfg):
    from .. import __version__
    return dict(kind=kind, propagon=__version__, references=refs, config=cfg)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _noise_dbm_per_re(scs, nf_db):
    return -174.0 + 10 * np.log10(scs) + nf_db


def _sector_of(xy):
    """Geometry-based association to one of the three sectors of the site at 0."""
    b = np.rad2deg(np.arctan2(xy[..., 1], xy[..., 0]))
    d = np.abs((b[..., None] - np.asarray(SECTOR_BEARINGS) + 180) % 360 - 180)
    return np.argmin(d, axis=-1)


def _drop_macro(n, isd, min_d, rng, indoor_frac):
    """UEs in the hexagon of the centre site; TR 38.901 indoor floors (4-8 floor buildings)."""
    xy = drop_in_hexagon(n, isd, rng, min_d)
    indoor = rng.random(n) < indoor_frac
    n_fl = rng.integers(4, 9, n)
    fl = np.floor(rng.random(n) * n_fl) + 1
    h = np.where(indoor, 3 * (fl - 1) + 1.5, 1.5)
    return xy, h, indoor


def _in_hexagon(xy, isd):
    r = isd / np.sqrt(3)
    x, y = np.abs(xy[..., 0]), np.abs(xy[..., 1])
    return (x <= np.sqrt(3) / 2 * r) & (y + x / np.sqrt(3) <= r)


def trajectory(start, speed, duration, dt, option: int = 1, mean_interval: float = 5.0,
               granularity: float = 0.1, max_turn_deg: float = 45.0, heading_deg=None,
               rng=None, sub_interval: float = 0.1):
    """UE trajectory of TR 38.843 Clause 6.3.1 (temporal beam prediction).

    ``option`` 1: straight legs whose durations are exponential (mean
    ``mean_interval`` s, rounded to ``granularity``), turning by
    U(-``max_turn_deg``, ``max_turn_deg``) at the end of each leg; 2: the same
    turn spread over sub-intervals of ``sub_interval`` s; 3: one straight line.
    Returns positions ``(T, 3)`` sampled every ``dt`` seconds and the heading
    (degrees) at each sample."""
    rng = np.random.default_rng(rng)
    T = int(round(duration / dt)) + 1
    t = np.arange(T) * dt
    h0 = rng.uniform(0, 360) if heading_deg is None else float(heading_deg)
    fine = min(dt, sub_interval) / 4
    tf = np.arange(0, duration + fine, fine)
    head = np.full(tf.size, h0)
    if option in (1, 2):
        t0, h = 0.0, h0
        while t0 < duration:
            L = max(granularity, np.round(rng.exponential(mean_interval) / granularity) * granularity)
            turn = rng.uniform(-max_turn_deg, max_turn_deg)
            seg = (tf >= t0) & (tf < t0 + L)
            if option == 1:
                head[seg] = h
                h = h + turn
            else:
                n_sub = max(1, int(round(L / sub_interval)))
                k = np.floor((tf[seg] - t0) / sub_interval).clip(0, n_sub - 1)
                head[seg] = h + turn * k / n_sub
                h = h + turn
            t0 += L
    elif option != 3:
        raise ValueError("option must be 1, 2 or 3")
    v = speed * np.stack([np.cos(np.deg2rad(head)), np.sin(np.deg2rad(head))], -1)
    xy = np.asarray(start, float)[:2] + np.concatenate([[[0.0, 0.0]], np.cumsum(v[:-1] * fine, 0)])
    pos = np.stack([np.interp(t, tf, xy[:, 0]), np.interp(t, tf, xy[:, 1])], -1)
    z = np.full(T, float(np.asarray(start, float)[2]) if len(start) > 2 else 1.5)
    return np.column_stack([pos, z]), np.interp(t, tf, head)


def dft_beams(positions, wavelength, azimuths_deg, zeniths_deg, boresight_deg=0.0):
    """Steering weights ``(n_elements, n_beams)`` towards every (azimuth,
    zenith) pair (azimuth fastest) for elements at ``positions`` (metres, local
    coordinates); unit-norm columns."""
    az = np.deg2rad(np.asarray(azimuths_deg, float) + boresight_deg)
    ze = np.deg2rad(np.asarray(zeniths_deg, float))
    A, Z = np.meshgrid(az, ze)
    u = np.stack([np.sin(Z) * np.cos(A), np.sin(Z) * np.sin(A), np.cos(Z)], -1).reshape(-1, 3)
    w = np.exp(1j * 2 * np.pi / wavelength * (np.asarray(positions) @ u.T))
    return w / np.sqrt(len(positions))


def _sin_grid(n, half_width_deg):
    s = np.sin(np.deg2rad(half_width_deg))
    return np.rad2deg(np.arcsin(np.linspace(-s, s, n) if n > 1 else np.zeros(1)))


def _subarray_ports(rows, cols, n_pol, rows_per_port, v_spacing, zenith_tilt_deg):
    """Element-to-port matrix for (M, N, P) elements virtualised into
    (M / rows_per_port, N, P) ports with the TR 38.901 Sec. 7.3 tilt weights.
    Element order: polarization fastest, then rows, then columns."""
    mp = rows // rows_per_port
    W = np.zeros((rows * cols * n_pol, mp * cols * n_pol), complex)
    t = np.deg2rad(zenith_tilt_deg)
    for c in range(cols):
        for r in range(rows):
            m, k = divmod(r, rows_per_port)
            for p in range(n_pol):
                e = (c * rows + r) * n_pol + p
                port = (c * mp + m) * n_pol + p
                W[e, port] = np.exp(-1j * 2 * np.pi * k * v_spacing * np.cos(t)) / np.sqrt(rows_per_port)
    return W


def _freq_response(ch, freqs, excess_delay=True):
    tau = ch.delays
    if excess_delay:
        tau = tau - tau.min(axis=-1, keepdims=True)
    return _backend.frequency_response(ch.coeff, tau, freqs)


# --------------------------------------------------------------------------- #
# CSI feedback (Table 6.2.1-1)
# --------------------------------------------------------------------------- #
def csi_dataset(n_ue: int = 200, purpose: str = "compression", fc: float = 2e9, ports: int = 32,
                ue_antennas: int = 4, bandwidth: float = 10e6, scs: float = 15e3,
                n_prb: int | None = None, subband_prb: int = 4, rank: int = 2,
                n_snapshots: int | None = None, period: float = 5e-3, speed_kmh=30.0,
                isd: float = 200.0, h_bs: float = 25.0, zenith_tilt_deg: float = 102.0,
                tx_power_dbm: float | None = None, noise_figure_db: float = 9.0,
                scenario="UMa", seed: int = 0, progress: bool = False) -> Dataset:
    """CSI dataset for AI/ML CSI compression or prediction (TR 38.843 Table 6.2.1-1).

    ``purpose="compression"``: one snapshot per UE, 80 % indoor (3 km/h) and
    20 % outdoor (30 km/h). ``"prediction"``: outdoor UEs moving at
    ``speed_kmh`` (a number, or a list to draw from per UE) with a CSI
    snapshot every ``period`` s (5 ms CSI-RS periodicity), ``n_snapshots``
    (default 20) per UE.

    Arrays: ``H`` (U, T, PRB, rx, ports) downlink channel at the centre of
    each PRB with path loss, ``W`` (U, T, subbands, rank, ports) eigenvectors
    of the subband channel covariance (the usual compression target; row r is
    the conjugated precoder of layer r: the layers of one PRB arrive as
    ``H @ W.conj().T``),
    ``eigval`` (U, T, subbands, rank), ``snr_db`` (U, T) wideband SNR per
    receive antenna, ``position`` (U, T, 3), ``los``, ``indoor``,
    ``speed_kmh``, ``sector`` (U,).

    ``n_prb`` defaults to floor(bandwidth / (12 scs)); give the NR transmission
    bandwidth configuration (fewer PRBs, guard bands) to match a carrier
    exactly. ``tx_power_dbm`` defaults to the table's 41 dBm per 10 MHz
    (44 dBm at 20 MHz, 47 dBm at 40 MHz)."""
    if purpose not in ("compression", "prediction"):
        raise ValueError("purpose must be 'compression' or 'prediction'")
    if ports not in (16, 32):
        raise ValueError("ports must be 32 ((8,8,2) elements) or 16 ((8,4,2))")
    if ue_antennas not in (2, 4):
        raise ValueError("ue_antennas must be 4 ((1,2,2)) or 2 ((1,1,2))")
    rng = np.random.default_rng(seed)
    n_prb = int(n_prb or np.floor(bandwidth / (12 * scs)))
    n_sb = int(np.ceil(n_prb / subband_prb))
    T = 1 if purpose == "compression" and n_snapshots is None else int(n_snapshots or 20)
    if tx_power_dbm is None:
        tx_power_dbm = 41.0 + 10 * np.log10(bandwidth / 10e6)
    cols = 8 if ports == 32 else 4
    bs_arr = AntennaArray(8, cols, "X", "3gpp", v_spacing=0.8, h_spacing=0.5)
    Wp = _subarray_ports(8, cols, 2, 4, 0.8, zenith_tilt_deg)
    ue_arr = AntennaArray(1, 2 if ue_antennas == 4 else 1, "X", "omni", h_spacing=0.5)
    sim = Simulation(scenario, fc=fc, seed=seed)

    if purpose == "compression":
        xy, h_ut, indoor = _drop_macro(n_ue, isd, 35.0, rng, 0.8)
        speed = np.where(indoor, 3.0, 30.0)
    else:
        xy, h_ut, indoor = _drop_macro(n_ue, isd, 35.0, rng, 0.0)
        sp = np.atleast_1d(np.asarray(speed_kmh, float))
        speed = rng.choice(sp, n_ue)
    high_loss = rng.random(n_ue) < 0.5
    sector = _sector_of(xy)
    k = np.arange(n_prb)
    carriers = ((k + 0.5) * 12 * scs - n_prb * 12 * scs / 2) / bandwidth
    freqs = carriers * bandwidth

    H = np.zeros((n_ue, T, n_prb, ue_arr.n_elements, ports), np.complex64)
    W = np.zeros((n_ue, T, n_sb, rank, ports), np.complex64)
    ev = np.zeros((n_ue, T, n_sb, rank), np.float32)
    pos = np.zeros((n_ue, T, 3))
    los = np.zeros(n_ue, bool)
    gain = np.zeros((n_ue, T))
    for u in range(n_ue):
        if progress and u % 50 == 0:
            print(f"csi_dataset: UE {u}/{n_ue}")
        start = np.array([xy[u, 0], xy[u, 1], h_ut[u]])
        v = speed[u] / 3.6
        if T == 1:
            track = Track.static(start)
        else:
            hd = rng.uniform(0, 360)
            P = start + np.outer(np.arange(T) * v * period, [np.cos(np.deg2rad(hd)), np.sin(np.deg2rad(hd)), 0])
            track = Track(P, np.arange(T) * period, np.tile([hd, 0, 0], (T, 1)))
        tx = Transmitter([0.0, 0.0, h_bs], bs_arr, orientation=(SECTOR_BEARINGS[sector[u]], 0.0, 0.0),
                         name=f"sector{sector[u]}")
        rx = Receiver(track, ue_arr, indoor=bool(indoor[u]), high_loss=bool(high_loss[u]), name=f"ue{u}")
        ch = sim.run(tx, rx, segment_length=None)
        Hf = _freq_response(ch, freqs) @ Wp                      # (T, PRB, rx, ports)
        H[u] = Hf
        pos[u] = track.positions
        los[u] = str(ch.segments[0]["state"]).upper().startswith("LOS")
        gain[u] = 10 * np.log10(np.mean(np.abs(Hf) ** 2, axis=(1, 3)).mean(-1) * ports + 1e-300)
        for s in range(n_sb):
            hs = Hf[:, s * subband_prb:(s + 1) * subband_prb]       # (T, prb, rx, ports)
            R = np.einsum("tfrp,tfrq->tpq", hs.conj(), hs)
            w, V = np.linalg.eigh(R)
            W[u, :, s] = np.swapaxes(V[..., ::-1][..., :rank], -1, -2).conj()
            ev[u, :, s] = w[..., ::-1][..., :rank]
    p_re = tx_power_dbm - 10 * np.log10(n_prb * 12)
    snr = p_re + gain - 10 * np.log10(ports) - _noise_dbm_per_re(scs, noise_figure_db)
    meta = _meta("csi", ["3GPP TR 38.843 V19.0.0 Table 6.2.1-1", "3GPP TR 38.901 V19.5.0"],
                 purpose=purpose, fc=fc, ports=ports, ue_antennas=ue_antennas, bandwidth=bandwidth,
                 scs=scs, n_prb=n_prb, subband_prb=subband_prb, rank=rank, period=period,
                 isd=isd, h_bs=h_bs, zenith_tilt_deg=zenith_tilt_deg, tx_power_dbm=tx_power_dbm,
                 noise_figure_db=noise_figure_db, scenario=str(getattr(sim.scenario, "name", scenario)),
                 seed=seed, bs_array="(M,N,P,Mg,Ng,Mp,Np)=(8,%d,2,1,1,2,%d), (dH,dV)=(0.5,0.8) lambda" % (cols, cols),
                 association="geometric: centre site, sector by bearing",
                 note="H includes path loss; SNR per receive antenna without beamforming gain")
    return Dataset("csi", dict(H=H, W=W, eigval=ev, snr_db=snr.astype(np.float32), position=pos,
                               los=los, indoor=indoor, speed_kmh=speed, sector=sector), meta)


# --------------------------------------------------------------------------- #
# Beam management (Table 6.3.1-1)
# --------------------------------------------------------------------------- #
def _ue_two_panels(fc):
    from ..arrayant import gen_3gpp_3d
    a = gen_3gpp_3d(1, 4, fc, 3)
    return a.copy().rotate(z_deg=90).append(a.copy().rotate(z_deg=-90))


def beam_dataset(n_ue: int = 200, mode: str = "spatial", fc: float = 30e9, n_tx_beams: int = 32,
                 n_rx_beams: int = 4, n_snapshots: int = 10, period: float = 0.04,
                 speed_kmh: float = 30.0, trajectory_option: int = 1, bandwidth: float = 80e6,
                 scs: float = 120e3, n_rsrp_carriers: int = 16, tx_power_dbm: float = 40.0,
                 noise_figure_db: float = 10.0, isd: float = 200.0, h_bs: float = 25.0,
                 tx_zeniths_deg=None, tx_half_width_deg: float = 60.0, set_b=None,
                 scenario="UMa", seed: int = 0, progress: bool = False) -> Dataset:
    """Beam-management dataset: L1-RSRP of every gNB Tx beam and UE Rx beam
    (TR 38.843 Table 6.3.1-1, BM-Case1 spatial and BM-Case2 temporal).

    ``mode="spatial"``: static UEs, 80 % indoor (3 km/h). ``"temporal"``:
    outdoor UEs on trajectories (Clause 6.3.1 option ``trajectory_option``)
    at ``speed_kmh``, one measurement every ``period`` s, ``n_snapshots``
    per UE (observation plus prediction window); trajectories that leave the
    serving site's hexagon are re-drawn.

    Tx beams: ``n_tx_beams`` = (azimuths x zeniths), azimuths uniform in sine
    over +/- ``tx_half_width_deg`` around the sector boresight and 4 zenith
    angles (default 95 to 110 deg). Rx beams: ``n_rx_beams`` azimuth beams on
    each of the two UE panels. RSRP is the mean over subcarriers and both
    Tx polarizations, summed over the two Rx polarizations, at
    ``tx_power_dbm`` spread over the band.

    Arrays: ``rsrp_dbm`` (U, T, tx beams, rx beams), ``best_tx`` (U, T),
    ``best_pair`` (U, T, 2), ``snr_db`` (U, T) of the best pair,
    ``position`` (U, T, 3), ``heading_deg`` (U, T), ``los``, ``indoor``,
    ``sector`` (U,). ``meta['set_b']`` lists the Set B beams (default every
    other azimuth at every other zenith, a quarter of the beams)."""
    if mode not in ("spatial", "temporal"):
        raise ValueError("mode must be 'spatial' or 'temporal'")
    if n_tx_beams % 4:
        raise ValueError("n_tx_beams must be a multiple of 4 (azimuths x 4 zeniths)")
    rng = np.random.default_rng(seed)
    lam = C / fc
    zen = np.linspace(95.0, 110.0, 4) if tx_zeniths_deg is None else np.asarray(tx_zeniths_deg, float)
    n_az = n_tx_beams // len(zen)
    az = _sin_grid(n_az, tx_half_width_deg)
    bs_arr = AntennaArray(4, 8, "X", "3gpp").with_fc(fc)
    ep = bs_arr.element_positions()
    pol_tx = np.tile([0, 1], bs_arr.rows * bs_arr.cols)
    Wt = np.zeros((bs_arr.n_elements, 2, n_tx_beams), complex)
    for p in range(2):
        m = pol_tx == p
        Wt[m, p] = dft_beams(ep[m], lam, az, zen).conj()         # sent with the conjugate of the steering vector
    ue = _ue_two_panels(fc)
    upos, pat = ue.positions, ue.element_pattern
    rx_az = _sin_grid(n_rx_beams, 60.0)
    Wr = np.zeros((ue.n_elements, 2, 2 * n_rx_beams), complex)
    for panel, bore in ((0, 90.0), (1, -90.0)):
        for p in range(2):
            m = pat == 2 * panel + p
            Wr[m, p, panel * n_rx_beams:(panel + 1) * n_rx_beams] = dft_beams(upos[m], lam, rx_az, [90.0], bore)
    n_sc = 12 * int(np.floor(bandwidth / (12 * scs)))
    freqs = (np.arange(n_rsrp_carriers) + 0.5) / n_rsrp_carriers * bandwidth - bandwidth / 2
    T = 1 if mode == "spatial" else int(n_snapshots)
    sim = Simulation(scenario, fc=fc, seed=seed)

    xy, h_ut, indoor = _drop_macro(n_ue, isd, 35.0, rng, 0.8 if mode == "spatial" else 0.0)
    high_loss = rng.random(n_ue) < 0.5
    sector = _sector_of(xy)
    R = np.zeros((n_ue, T, n_tx_beams, 2 * n_rx_beams), np.float32)
    pos = np.zeros((n_ue, T, 3))
    head = np.zeros((n_ue, T))
    los = np.zeros(n_ue, bool)
    p_re = tx_power_dbm - 10 * np.log10(n_sc)
    for u in range(n_ue):
        if progress and u % 50 == 0:
            print(f"beam_dataset: UE {u}/{n_ue}")
        start = np.array([xy[u, 0], xy[u, 1], h_ut[u]])
        if T == 1:
            hd = rng.uniform(0, 360)
            track = Track.static(start, (hd, 0.0, 0.0))
            P, hh = start[None], np.array([hd])
        else:
            for _ in range(50):
                P, hh = trajectory(start, speed_kmh / 3.6, (T - 1) * period, period, trajectory_option, rng=rng)
                if _in_hexagon(P[:, :2], isd).all() and np.hypot(P[:, 0], P[:, 1]).min() >= 35.0:
                    break
            track = Track(P, np.arange(T) * period, np.column_stack([hh, np.zeros(T), np.zeros(T)]))
            sector[u] = _sector_of(P[0, :2])
        tx = Transmitter([0.0, 0.0, h_bs], bs_arr, orientation=(SECTOR_BEARINGS[sector[u]], 0.0, 0.0),
                         name=f"sector{sector[u]}")
        rx = Receiver(track, ue, indoor=bool(indoor[u]), high_loss=bool(high_loss[u]), name=f"ue{u}")
        ch = sim.run(tx, rx, segment_length=None)
        Hf = _freq_response(ch, freqs)                               # (T, F, rx, tx)
        y = np.einsum("tfre,epb->tfrpb", Hf, Wt)                     # tx beams per pol
        z = np.einsum("rqk,tfrpb->tfqkpb", Wr.conj(), y)             # rx beams per pol
        pw = np.mean(np.abs(z) ** 2, axis=(1, 4)).sum(axis=1)        # (T, rx beams, tx beams)
        R[u] = 10 * np.log10(np.swapaxes(pw, 1, 2) + 1e-300) + p_re
        pos[u], head[u] = P, hh
        los[u] = str(ch.segments[0]["state"]).upper().startswith("LOS")
    flat = R.reshape(n_ue, T, -1).argmax(-1)
    best_pair = np.stack(np.unravel_index(flat, R.shape[2:]), -1)
    best_tx = R.max(-1).argmax(-1)
    snr = R.reshape(n_ue, T, -1).max(-1) - _noise_dbm_per_re(scs, noise_figure_db)
    if set_b is None:   # every other azimuth and every other zenith (a quarter of Set A)
        zi, ai_ = np.meshgrid(np.arange(0, len(zen), 2), np.arange(0, n_az, 2), indexing="ij")
        sb = (zi * n_az + ai_).ravel()
    else:
        sb = np.asarray(set_b, int)
    meta = _meta("beam", ["3GPP TR 38.843 V19.0.0 Table 6.3.1-1 and Clause 6.3.1 (UE trajectories)",
                          "3GPP TR 38.901 V19.5.0"],
                 mode=mode, fc=fc, n_tx_beams=n_tx_beams, n_rx_beams_per_panel=n_rx_beams, period=period,
                 speed_kmh=speed_kmh, trajectory_option=trajectory_option, bandwidth=bandwidth, scs=scs,
                 tx_power_dbm=tx_power_dbm, noise_figure_db=noise_figure_db, isd=isd, h_bs=h_bs,
                 tx_azimuths_deg=az, tx_zeniths_deg=zen, rx_azimuths_deg=rx_az, set_b=sb,
                 scenario=str(getattr(sim.scenario, "name", scenario)), seed=seed,
                 beam_index="tx = zenith * n_az + azimuth; rx = panel * n_rx_beams + beam (panel 0 left, 1 right)",
                 elements="TR 38.901 Table 7.3-1 element at gNB and UE (stand-in for the TR 38.802 patterns)",
                 association="geometric: centre site, sector by bearing at the first snapshot")
    return Dataset("beam", dict(rsrp_dbm=R, best_tx=best_tx, best_pair=best_pair, snr_db=snr.astype(np.float32),
                                position=pos, heading_deg=head, los=los, indoor=indoor, sector=sector), meta)


# --------------------------------------------------------------------------- #
# Positioning (Table 6.4.1-1, TR 38.857 Table 6-1)
# --------------------------------------------------------------------------- #
_POS_FR = {"FR1": dict(fc=3.5e9, bandwidth=100e6, scs=30e3, ue_nf=9.0, bs_cols=4),
           "FR2": dict(fc=28e9, bandwidth=400e6, scs=120e3, ue_nf=13.0, bs_cols=8)}


def inf_trp_positions(hall=(120.0, 60.0), spacing=None, height: float = 8.0):
    """The 18 gNBs of TR 38.843 Table 6.4.1-1: square lattice with spacing D,
    D/2 from the walls (D = 20 m for 120 x 60 m, 50 m for 300 x 150 m)."""
    L, W = hall[:2]
    D = spacing if spacing is not None else (20.0 if L <= 120 else 50.0)
    xs = np.arange(D / 2, L, D)
    ys = np.arange(D / 2, W, D)
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, height)])


def positioning_dataset(n_ue: int = 200, fr: str = "FR1", hall=(120.0, 60.0, 10.0), spacing=None,
                        h_bs: float = 8.0, h_ut: float = 1.5, clutter=(0.6, 6.0, 2.0), n_taps: int = 256,
                        ports: str = "first", tx_power_dbm: float = 24.0, seed: int = 0,
                        progress: bool = False) -> Dataset:
    """Positioning dataset (TR 38.843 Table 6.4.1-1, InF-DH): channel impulse
    responses from the 18 TRPs to UEs dropped uniformly over the hall, with
    absolute time of arrival (TR 38.901 Clause 7.6.9) so that delays carry
    the geometry.

    ``fr``: ``"FR1"`` (3.5 GHz, 100 MHz, 30 kHz; gNB (4, 4, 2) single sector
    facing down) or ``"FR2"`` (28 GHz, 400 MHz, 120 kHz; gNB (4, 8, 2), three
    sectors, the one facing the UE is used), per TR 38.857 Table 6-1.
    ``clutter``: (density r, height h_c, size d_clutter). ``ports``:
    ``"first"`` keeps the first gNB and UE element pair, ``"all"`` keeps
    all pairs. ``n_taps`` samples at 1 / bandwidth from the TRP's
    transmission time (the CIR window starts at 0 s).

    Arrays: ``cir`` (U, 18, pairs, n_taps), ``toa_ns`` (U, 18) LOS
    propagation time, ``first_path_ns`` (U, 18) earliest path, ``los``
    (U, 18), ``rsrp_dbm`` (U, 18), ``position`` (U, 3); ``meta['trp']`` holds
    the TRP positions."""
    from ..scenarios.tr38901 import InF
    if fr not in _POS_FR:
        raise ValueError("fr must be 'FR1' or 'FR2'")
    cfg = _POS_FR[fr]
    rng = np.random.default_rng(seed)
    L, W = hall[:2]
    H = hall[2] if len(hall) > 2 else 10.0
    trp = inf_trp_positions(hall, spacing, h_bs)
    r, hc, dc = clutter
    sc = InF("DH", hall=(L, W, H), clutter_density=r, clutter_height=hc, clutter_size=dc)
    sim = Simulation(sc, fc=cfg["fc"], seed=seed, absolute_toa=True)
    bs_arr = AntennaArray(4, cfg["bs_cols"], "X", "3gpp")
    ue_arr = AntennaArray(1, 2, "X", "omni", h_spacing=0.5)
    bw, scs = cfg["bandwidth"], cfg["scs"]
    nf = int(round(bw / scs))
    freqs = (np.arange(nf) - nf // 2) * scs
    n_pairs = 1 if ports == "first" else bs_arr.n_elements * ue_arr.n_elements
    xy = np.column_stack([rng.uniform(0, L, n_ue), rng.uniform(0, W, n_ue)])
    cir = np.zeros((n_ue, len(trp), n_pairs, n_taps), np.complex64)
    toa = np.zeros((n_ue, len(trp)))
    fp = np.zeros((n_ue, len(trp)))
    los = np.zeros((n_ue, len(trp)), bool)
    rsrp = np.zeros((n_ue, len(trp)), np.float32)
    p_re = tx_power_dbm - 10 * np.log10(nf)
    for u in range(n_ue):
        if progress and u % 20 == 0:
            print(f"positioning_dataset: UE {u}/{n_ue}")
        upos = np.array([xy[u, 0], xy[u, 1], h_ut])
        rx = Receiver(position=upos, array=ue_arr, name=f"ue{u}")
        for b, bpos in enumerate(trp):
            if fr == "FR1":
                orient = (0.0, 90.0, 0.0)
            else:
                d = upos - bpos
                s = _sector_of(d[None, :2])[0]
                orient = (SECTOR_BEARINGS[s], 0.0, 0.0)
            tx = Transmitter(bpos, bs_arr, orientation=orient, name=f"trp{b}")
            ch = sim.run(tx, rx, segment_length=None)
            c = ch.coeff[:, :1, :1] if ports == "first" else ch.coeff
            Hf = _backend.frequency_response(c, ch.delays, freqs)[0]          # (F, rx, tx)
            h = np.fft.ifft(np.fft.ifftshift(Hf.reshape(nf, -1), axes=0), axis=0) * np.sqrt(nf)
            cir[u, b] = h[:n_taps].T
            toa[u, b] = np.linalg.norm(upos - bpos) / C * 1e9
            fp[u, b] = ch.delays[0].min() * 1e9
            los[u, b] = str(ch.segments[0]["state"]).upper().startswith("LOS")
            rsrp[u, b] = 10 * np.log10(np.mean(np.abs(ch.coeff[0]) ** 2) * ch.coeff.shape[-1] + 1e-300) + p_re
    meta = _meta("positioning", ["3GPP TR 38.843 V19.0.0 Table 6.4.1-1", "3GPP TR 38.857 V17.0.0 Table 6-1",
                                 "3GPP TR 38.901 V19.5.0 Clause 7.6.9 (absolute time of arrival)"],
                 fr=fr, fc=cfg["fc"], bandwidth=bw, scs=scs, hall=[L, W, H], clutter=list(clutter),
                 h_bs=h_bs, h_ut=h_ut, n_taps=n_taps, tap_ns=1e9 / bw, ports=ports, tx_power_dbm=tx_power_dbm,
                 ue_noise_figure_db=cfg["ue_nf"], trp=trp, seed=seed,
                 cir_note="IFFT of the frequency response over the band; tap n at n / bandwidth after transmission")
    return Dataset("positioning", dict(cir=cir, toa_ns=toa, first_path_ns=fp, los=los, rsrp_dbm=rsrp,
                                       position=np.column_stack([xy, np.full(n_ue, h_ut)])), meta)


# --------------------------------------------------------------------------- #
# Metrics (TR 38.843 Clauses 6.2.1 and 6.3.1)
# --------------------------------------------------------------------------- #
def sgcs(w_hat, w):
    """Squared generalized cosine similarity per layer, averaged over
    subbands: mean_s |w_hat^H w|^2 / (|w_hat|^2 |w|^2). Arrays
    ``(..., subbands, layers, ports)``; returns ``(..., layers)`` (SGCS is
    computed separately for each layer, TR 38.843 Clause 6.2.1)."""
    a, b = np.asarray(w_hat), np.asarray(w)
    num = np.abs(np.sum(a.conj() * b, -1)) ** 2
    den = np.sum(np.abs(a) ** 2, -1) * np.sum(np.abs(b) ** 2, -1)
    return np.mean(num / np.maximum(den, 1e-300), axis=-2)


def beam_metrics(scores, rsrp_dbm, k: int = 2) -> dict:
    """Top-1 (%), Top-K/1 (%) and the average L1-RSRP difference (dB) of the
    Top-1 predicted Tx beam (TR 38.843 Clause 6.3.1, genie-aided Top-1 Tx
    beam: Option A, the Tx beam of the largest L1-RSRP over all Tx and Rx
    beams). ``scores`` ``(N, tx beams)`` (higher is better: predicted RSRP
    or probability); ``rsrp_dbm`` ``(N, tx beams, rx beams)`` or
    ``(N, tx beams)`` of the true channel."""
    s = np.asarray(scores, float).reshape(-1, np.shape(scores)[-1])
    r = np.asarray(rsrp_dbm, float)
    r = r.reshape(s.shape[0], s.shape[1], -1).max(-1)
    genie = r.argmax(-1)
    order = np.argsort(-s, axis=-1)
    top1 = order[:, 0]
    idx = np.arange(len(s))
    return {"top1": float(100.0 * np.mean(top1 == genie)),
            f"top{k}/1": float(100.0 * np.mean((order[:, :k] == genie[:, None]).any(-1))),
            "rsrp_diff_db": float(np.mean(r[idx, genie] - r[idx, top1]))}
