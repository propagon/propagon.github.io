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
    _, p1 = L.psd(L.ofdm_modulate(g, c, window=w_show)[0], c.sample_rate, nf)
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


# --- module 2: channel coding ----------------------------------------------------------------
_DB2 = 10 * np.log10(2.0)          # QPSK Es/N0 = BPSK Es/N0 per coded bit + 3 dB


def _qpsk_llrs(cw, snr_db, rng):
    """Coded bits as QPSK (TS 38.211 5.1.3) through AWGN at Es/N0 = snr_db: exact LLRs."""
    x = L.modulate(cw.ravel(), "qpsk")
    n0 = float(L.snr_to_n0(snr_db))
    return L.demodulate(L.awgn(x, n0=n0, rng=rng), "qpsk", n0).reshape(cw.shape)


def _cross(snr, bler, target):
    """SNR where a falling BLER curve first drops below ``target`` (log interpolation)."""
    s, b = np.asarray(snr, float), np.asarray(bler, float)
    for i in range(1, b.size):
        if b[i - 1] >= target > b[i]:
            lo, hi = np.log10(max(b[i - 1], 1e-9)), np.log10(max(b[i], 1e-9))
            t = (np.log10(target) - lo) / (hi - lo) if hi != lo else 0.0
            return round(float(s[i - 1] + t * (s[i] - s[i - 1])), 2)
    return None


def _snr_grid(k, n, step, below, above):
    """QPSK Es/N0 grid around the point where the finite-length bound gives BLER 0.5."""
    fine = np.arange(-20.0, 30.0, 0.05)
    s50 = float(fine[np.argmax(L.bler_normal_approx(k, n, fine - _DB2) < 0.5)])
    start = np.floor((s50 - below) / step) * step
    return np.round(np.arange(start, s50 + above + 1e-9, step), 2)


def _polar_roles(code, n_payload):
    """Role of every u index of a polar code: 0 frozen, 1 payload, 2 CRC, 3 PC, 4 frozen by rate matching."""
    role = np.zeros(code.N, int)
    src = np.asarray(code.interleaver)[np.arange(code.data.size)]     # c'_k = c_Pi(k)
    role[code.data] = np.where(src < n_payload, 1, 2)
    role[code.pc] = 3
    seq = [q for q in L.tables.coding_tables()["polar_sequence"] if q < code.N]
    rank = np.empty(code.N, int)
    rank[seq] = np.arange(code.N)
    floor = rank[code.info].min()
    role[(role == 0) & (rank > floor)] = 4                           # would carry information otherwise
    return role, rank


def coding(kind="ldpc", k=500, rate=0.5, al=4, list_size=8, iters=20, blocks=100, seed=1):
    """Module 2: block error rate of the NR codes (TS 38.212) with QPSK in AWGN, next to the
    finite-length bound (normal approximation) and the capacity limit."""
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    k, blocks, list_size, iters = int(k), max(10, int(blocks)), int(list_size), int(iters)
    kpi, struct = {}, {}
    if kind == "ldpc":
        if not 24 <= k <= 8448:
            raise ValueError("LDPC demo: the transport block needs 24 to 8448 bits")
        R = float(rate)
        n = 2 * int(np.ceil(k / R / 2))
        lay = L.sch_layout(k, R, n, 2)
        decs = {"bp": "belief propagation", "nms": "normalised min-sum"}
        snrs = _snr_grid(k, n, 0.25 if n >= 1000 else 0.5, 0.0, 2.5 if n >= 1000 else 4.0)

        def run(s, active):
            tb = rng.integers(0, 2, (blocks, k), dtype=np.int8)
            y = _qpsk_llrs(L.sch_encode(tb, R, n, 2), s, rng)
            return {d: int(np.sum(~L.sch_decode(y, k, R, 2, max_iter=iters, algorithm=d).tb_ok)) for d in active}

        # base graph rows that carry transmitted parity bits (the decoder skips the others)
        kb = 22 if lay.bg == 1 else 10
        seen = L.ldpc_rate_recover(np.ones(lay.E[0]), 0, 2, lay.bg, lay.Z, lay.n_filler)
        last = 2 + int(np.flatnonzero(seen)[-1]) // lay.Z
        rows = min(46 if lay.bg == 1 else 42, max(4, last - kb + 1))
        cols = kb + rows
        ils = L.lifting_sizes()[lay.Z]
        z = [[None] * cols for _ in range(rows)]
        for r, c, v in L.tables.coding_tables()[f"bg{lay.bg}"]:
            if r < rows and c < cols:
                z[r][c] = int(v[ils]) % lay.Z
        struct = {"type": "bg", "z": z, "x": list(range(cols)), "y": list(range(rows)), "rows_all": 46 if lay.bg == 1 else 42,
                  "cols_all": 68 if lay.bg == 1 else 52}
        kpi = {"bg": lay.bg, "Z": lay.Z, "C": lay.C, "K": lay.K, "N": lay.N, "filler": lay.n_filler, "E": lay.E[0],
               "crc": lay.crc, "rows": rows}
    elif kind in ("dci", "uci"):
        if kind == "dci":
            n = 108 * int(al)                    # 6 REGs x 9 data REs x 2 bits per CCE
            if not 1 <= k <= 140:
                raise ValueError("DCI demo: the payload needs 1 to 140 bits")
            code = L.dci_code(k, n)
            n_payload = max(k, 12)
        else:
            if not 12 <= k <= 1706:
                raise ValueError("UCI demo: polar-coded UCI carries 12 to 1706 bits")
            n = 2 * int(np.ceil(k / float(rate) / 2))
            lay = L.uci_layout(k, n)
            code = lay["code"]
            n_payload = code.K - int(lay["crc"])
        if code.K + code.n_pc > code.E:
            raise ValueError(f"{code.K + code.n_pc} bits (with CRC and PC bits) do not fit in E = {code.E}")
        lists = sorted({1, list_size})
        decs = {str(ls): ("SC decoding (list 1)" if ls == 1 else f"CRC-aided SCL, list {ls}") for ls in lists}
        snrs = _snr_grid(k, n, 0.5, 0.0, 6.5)
        enc = (lambda a: L.dci_encode(a, n)) if kind == "dci" else (lambda a: L.uci_encode(a, n))
        dec = ((lambda y, ls: L.dci_decode(y, k, list_size=ls)) if kind == "dci"
               else (lambda y, ls: L.uci_decode(y, k, list_size=ls)))

        def run(s, active):
            a = rng.integers(0, 2, (blocks, k), dtype=np.int8)
            y = _qpsk_llrs(enc(a), s, rng)
            out = {}
            for d in active:
                b, ok = dec(y, int(d))
                out[d] = int(np.sum(~ok | np.any(b != a, axis=1)))
            return out

        role, rank = _polar_roles(code, n_payload)
        names = ["frozen", "payload", "CRC", "parity check (PC)", "frozen by rate matching"]
        struct = {"type": "polar", "groups": [{"name": names[g], "x": np.flatnonzero(role == g).tolist(),
                                               "y": rank[role == g].tolist()} for g in range(5) if np.any(role == g)]}
        kpi = {"N": code.N, "K": code.K, "E": code.E, "mode": code.rate_matching, "pc": code.n_pc,
               "crc": 24 if kind == "dci" else int(lay["crc"]), "C": 1 if kind == "dci" else lay["C"]}
    else:
        if not 3 <= k <= 11:
            raise ValueError("Reed-Muller demo: 3 to 11 bits")
        n = 2 * int(np.ceil(k / float(rate) / 2))
        decs = {"ml": "maximum likelihood"}
        snrs = _snr_grid(k, n, 0.5, 1.0, 5.0)

        def run(s, active):
            a = rng.integers(0, 2, (blocks, k), dtype=np.int8)
            b, _ = L.uci_decode(_qpsk_llrs(L.uci_encode(a, n), s, rng), k)
            return {"ml": int(np.sum(np.any(b != a, axis=1)))}

        M = np.array(L.tables.coding_tables()["rm_basis"])[:, :k]
        struct = {"type": "rm", "z": M.tolist(), "x": list(range(k)), "y": list(range(32))}
        kpi = {"E": n}
    curves = {d: ([], []) for d in decs}
    zeros = dict.fromkeys(decs, 0)
    for s in snrs:
        active = [d for d in decs if zeros[d] < 1]
        if not active:
            break
        for d, e in run(float(s), active).items():
            curves[d][0].append(float(s))
            curves[d][1].append(e / blocks)
            zeros[d] += e == 0
    fine = np.round(np.arange(snrs[0], snrs[-1] + 0.01, 0.1), 2)
    na = L.bler_normal_approx(k, n, fine - _DB2)
    cs = np.arange(-20.0, 30.0, 0.01)
    cap = round(float(cs[np.argmax(L.bi_awgn_capacity(cs - _DB2) >= k / n)]), 2)
    return {
        "version": L.__version__, "kind": kind, "k": k, "n": n, "rate": round(k / n, 4), "kpi": kpi,
        "struct": struct, "blocks": blocks, "cap": cap, "na10": _cross(fine, na, 0.1),
        "na_snr": _f(fine, 2), "na": _sig(np.maximum(na, 1e-12)),
        "curves": [{"id": d, "name": decs[d], "snr": [s for s, b in zip(*curves[d]) if b > 0],
                    "bler": [b for b in curves[d][1] if b > 0], "last": curves[d][0][-1] if curves[d][0] else None,
                    "s10": _cross(*curves[d], 0.1)} for d in decs],
        "snr_range": [float(snrs[0]), float(snrs[-1])], "ms": int(1000 * (time.time() - t0)),
    }


_MOD = {1: "pi/2-BPSK", 2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM", 10: "1024QAM"}


def coded(bandwidth="5,15", table="qam64", mcs_list="0,5,10,15,20,25", channel="AWGN", ds_ns=100.0,
          speed_kmh=3.0, fc_ghz=3.5, rx=1, blocks=10, algorithm="bp", seed=1):
    """Module 2: LDPC-coded NR link (TS 38.212 / 38.214) over a Propagon channel: BLER and
    throughput of each MCS against SNR, with the throughput envelope and the Shannon limit."""
    t0 = time.time()
    bw, scs = (float(v) for v in str(bandwidth).split(","))
    c = L.Carrier(bandwidth_mhz=bw, scs_khz=scs)
    rx, blocks, seed = int(rx), max(4, int(blocks)), int(seed)
    fc, v = float(fc_ghz) * 1e9, float(speed_kmh) / 3.6
    mcs_ids = sorted({int(x) for x in str(mcs_list).replace(";", ",").split(",") if x.strip()})
    if not mcs_ids or len(mcs_ids) > 10:
        raise ValueError("give 1 to 10 MCS indices, e.g. 0, 9, 17, 27")
    fading = channel != "AWGN"
    if channel.startswith("TDL"):
        tdl = cdl.TDL.from_3gpp(channel.split("-")[1], delay_spread=float(ds_ns) * 1e-9)
        times = L.channel_times(c, 1)

        def factory(r):
            return tdl.channel(fc=fc, speed=v, times=times, n_rx=rx, rng=r)
    elif channel == "UMa":
        pool = [_uma_channel(c, 1, v, rx, seed * 1000 + i, fc) for i in range(8)]

        def factory(r):
            return pool[int(r.integers(len(pool)))]
    else:
        factory = None
    step = 1.0 if fading else 0.5
    gain = 10 * np.log10(rx)                       # receive combining gain
    slot_s = 1e-3 / (scs / 15)
    res_per_s = c.n_rb * 12 * c.symbols_per_slot / slot_s
    rows = []
    for m in mcs_ids:
        qm, R = L.mcs(m, table)
        se = qm * float(R)
        th = 10 * np.log10(2 ** se - 1) - gain      # Shannon limit of this spectral efficiency
        s = np.ceil(th / step) * step
        s_max = min(40.0, th + (24.0 if fading else 4.0))
        snr, bl, tp = [], [], []
        info = None
        while s <= s_max + 1e-9:
            r = L.run_coded(c, m, table, [s], channel_factory=factory, n_blocks=blocks,
                            rng=np.random.default_rng([seed, m]), target_errors=max(3, blocks // 4),
                            algorithm=algorithm)
            snr.append(round(float(s), 2))
            bl.append(float(r.bler[0]))
            tp.append(round(float(r.throughput_mbps[0]), 4))
            info = r
            if r.bler[0] == 0:
                break
            s += step
        rows.append({"mcs": m, "qm": qm, "mod": _MOD[qm], "rate": round(float(R), 4), "se": round(se, 4),
                     "tbs": info.tbs, "C": info.code_blocks, "bg": info.base_graph,
                     "peak": round(info.tbs / slot_s / 1e6, 3), "snr": snr, "bler": bl, "tput": tp,
                     "s10": _cross(snr, bl, 0.1), "done": bl[-1] == 0})
    lo = min(r["snr"][0] for r in rows)
    hi = max(r["snr"][-1] for r in rows)
    grid = np.round(np.arange(lo, hi + 1e-9, step), 2)
    env = np.zeros(grid.size)
    for r in rows:
        t = np.interp(grid, r["snr"], r["tput"], left=0.0, right=r["peak"] if r["done"] else r["tput"][-1])
        env = np.maximum(env, t)
    sh = np.round(np.arange(lo - 2, hi + 2 + 1e-9, 0.25), 2)
    cap = res_per_s * np.log2(1 + rx * 10 ** (sh / 10)) / 1e6
    return {
        "version": L.__version__, "rows": rows, "grid": _f(grid, 2), "env": _f(env, 3),
        "shannon": {"snr": _f(sh, 2), "mbps": _f(cap, 3)},
        "carrier": {"n_rb": c.n_rb, "scs": scs, "bw": bw, "re_slot": c.n_rb * 12 * c.symbols_per_slot,
                    "slot_us": round(slot_s * 1e6, 1)},
        "blocks": blocks, "fading": fading, "ms": int(1000 * (time.time() - t0)),
    }
