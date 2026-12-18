"""Functions behind the Propagon Link demos on propagon.github.io/link/.

Each returns plain lists/dicts for the page's charts. They run the real propagon.link package
in the browser (Pyodide + NumPy); nothing is precomputed.
"""
import time

import numpy as np

import propagon as pg
from propagon import cdl
from propagon import link as L


def _f(x, nd=4):
    return [round(float(v), nd) for v in np.asarray(x).ravel()]


def _sig(x, nd=3):
    return [float(f"{float(v):.{nd}g}") for v in np.asarray(x).ravel()]


def _uma_channel(c, n_slots, speed, rx, seed, fc):
    v = max(speed, 0.01)
    sim = pg.Simulation("UMa", fc=fc, seed=seed)
    bs = pg.Transmitter(position=[0, 0, 25], array=pg.AntennaArray(rows=1, cols=1, polarization="V", element="3gpp"),
                        orientation=(0, 10, 0))
    n = c.symbols_per_slot * n_slots
    step = v * c.slot_samples(n_slots) / c.sample_rate / n
    tr = pg.Track.linear(start=[150, 60, 1.5], heading=90, distance=step * (n - 1) + 1e-9, speed=v, spacing=step)
    ch = sim.run(bs, pg.Receiver(tr, array=pg.AntennaArray(1, rx, "V", "omni")))
    ch.times = np.asarray(ch.times, float) - float(ch.times[0]) + L.channel_times(c, n_slots)[0]
    return ch


def ofdm(scheme="64qam", bandwidth_mhz=20.0, scs_khz=30.0, channel="TDL-C", ds_ns=100.0, speed_kmh=30.0,
         fc_ghz=3.5, rx=1, window=0, snr_max=40.0, domain="time", drops=2, seed=1):
    """Module 1: TS 38.211 modulation and OFDM over a Propagon channel, uncoded BER vs SNR."""
    t0 = time.time()
    c = L.Carrier(bandwidth_mhz=float(bandwidth_mhz), scs_khz=float(scs_khz))
    n_slots = 1 if c.nfft >= 2048 else 2
    rx = int(rx)
    fc = float(fc_ghz) * 1e9
    v = float(speed_kmh) / 3.6
    rng = np.random.default_rng(int(seed))
    snrs = np.arange(0.0, float(snr_max) + 0.1, 2.5 if snr_max <= 25 else 5.0)
    times = L.channel_times(c, n_slots, per_sample=2 if v > 0 else 0)
    if channel == "AWGN":
        factory = None
    elif channel.startswith("TDL"):
        tdl = cdl.TDL.from_3gpp(channel.split("-")[1], delay_spread=float(ds_ns) * 1e-9)

        def factory(r):
            return tdl.channel(fc=fc, speed=v, times=times, n_rx=rx, rng=r)
    else:
        def factory(r):
            return _uma_channel(c, n_slots, v, rx, int(r.integers(1 << 30)), fc)

    keep = int(np.argmin(np.abs(snrs - min(20.0, float(snr_max)))))
    r = L.run_uncoded(c, scheme, snrs, channel_factory=factory, n_drops=int(drops) if factory else 1,
                      n_slots=n_slots, domain=domain, window=int(window), rng=rng, keep=keep)
    ber = r.ber
    ok = ber > 0
    # constellation at the kept SNR (at most 3000 points)
    xh = r.last["x_hat"]
    sel = rng.choice(xh.size, min(3000, xh.size), replace=False)
    pts, _ = L.constellation(scheme)
    if scheme.startswith("pi"):
        pts = np.concatenate([pts, pts * 1j])
    # spectrum of one slot, rectangular and windowed
    g = L.modulate(L.random_bits(c.n_sc * c.symbols_per_slot * L.bits_per_symbol(scheme), rng), scheme)
    g = g.reshape(1, c.n_sc, -1, order="F")
    nf = 1024 if c.nfft <= 1024 else 2048
    w_show = int(window) if int(window) else int(min(c.cp_lengths(1).min() // 2, 64))
    f0, p0 = L.psd(L.ofdm_modulate(g, c, window=0)[0], c.sample_rate, nf)
    f1, p1 = L.psd(L.ofdm_modulate(g, c, window=w_show)[0], c.sample_rate, nf)
    step = max(1, nf // 400)
    oob = np.abs(f0) > 0.5 * c.occupied_bandwidth + 2 * c.scs
    # channel magnitude over the slot (first receive antenna)
    H = r.last["H"][:, :, 0, 0]
    ks = np.linspace(0, c.n_sc - 1, min(c.n_sc, 120)).astype(int)
    hm = 20 * np.log10(np.abs(H[:, ks]) + 1e-12)
    lv, cc = L.papr_ccdf(L.ofdm_modulate(g, c)[0], c)
    d = c.describe()
    snr_tab = np.arange(0, float(snr_max) + 0.1, 1.0)
    ref_rayl = L.ber_rayleigh(scheme, snr_tab) if factory else None
    return {
        "version": L.__version__, "pg_version": pg.__version__,
        "carrier": {"n_rb": c.n_rb, "nfft": c.nfft, "fs_mhz": round(c.sample_rate / 1e6, 3), "cp": d["cp_samples"],
                    "slot_us": round(1e3 * d["slot_duration_s"] * 1e3, 2), "mu": c.mu, "n_sc": c.n_sc,
                    "occ_mhz": round(c.occupied_bandwidth / 1e6, 2)},
        "fd_hz": round(v * fc / 299792458.0, 1), "fd_over_scs": round(v * fc / 299792458.0 / c.scs, 4),
        "snr": _f(snrs[ok], 2), "ber": _sig(ber[ok]), "snr_all": _f(snrs, 2), "ber_all": _sig(ber),
        "evm": _f(r.evm_percent, 2), "bits": int(r.bits[0]),
        "ref_snr": _f(snr_tab, 2), "ref_awgn": _sig(np.maximum(L.ber_awgn(scheme, snr_tab), 1e-12)),
        "ref_rayl": _sig(ref_rayl) if ref_rayl is not None else None,
        "const": {"x": _f(xh[sel].real, 3), "y": _f(xh[sel].imag, 3), "ix": _f(pts.real, 4), "iy": _f(pts.imag, 4),
                  "snr": float(snrs[keep]), "evm": round(float(r.evm_percent[keep]), 2)},
        "psd": {"f": _f(f0[::step] / 1e6, 3), "p0": _f(p0[::step], 1), "p1": _f(p1[::step], 1), "w": w_show,
                "oob0": round(float(np.mean(p0[oob])), 1), "oob1": round(float(np.mean(p1[oob])), 1)},
        "hm": {"z": [[round(float(v), 1) for v in row] for row in hm.T], "x": list(range(hm.shape[0])),
               "y": _f(c.subcarrier_frequencies()[ks] / 1e6, 2)},
        "papr": {"x": _f(lv, 2), "y": _f(cc, 4), "p01": round(float(lv[np.argmax(cc <= 0.01)]), 2)},
        "ms": int(1000 * (time.time() - t0)),
    }
