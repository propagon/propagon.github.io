"""Functions behind the Propagon Link demos on propagon.github.io/link/.

Each returns plain lists/dicts for the page's charts. They run the real propagon.link package
in the browser (Pyodide + NumPy); nothing is precomputed.
"""
import time
from fractions import Fraction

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


# --- Module 3: reference signals ------------------------------------------------------------------
def _sign_text(w):
    out = []
    for v in np.asarray(w).ravel():
        v = complex(v)
        out.append({1: "+1", -1: "-1"}.get(v.real, "") if abs(v.imag) < 1e-9 else ("+j" if v.imag > 0 else "-j"))
    return " ".join(out)


def _csi_symbols(spec, dmrs_syms, start, ns):
    """l0 (and l1) for a CSI-RS row clear of the DM-RS symbols, latest symbols first."""
    lp = max(spec["l_prime"])
    off = {0: set(), 1: set()}
    for _, _, li, ld in spec["locations"]:
        off[li] |= {ld + b for b in range(lp + 1)}
    bad = set(dmrs_syms)
    for l0 in range(ns - 1, -1, -1):
        s0 = {l0 + o for o in off[0]}
        if max(s0) >= ns or min(s0) < start or s0 & bad:
            continue
        if not off[1]:
            return l0, 8
        for l1 in range(12, 1, -1):
            s1 = {l1 + o for o in off[1]}
            if max(s1) < ns and min(s1) >= start and not s1 & bad and not s1 & s0:
                return l0, l1
    return None


def _srs_option(c, option, n_symbols_slot):
    """SRS option of the demo -> SRSConfig on the largest bandwidth row that fits the carrier."""
    if option == "off":
        return None
    ports, comb, nsym, hop = {"1c2": (1, 2, 1, False), "2c4": (2, 4, 1, False), "4c4": (4, 4, 2, False),
                             "hop": (1, 2, 4, True)}[option]
    from propagon.link.tables import rs_tables
    rows = rs_tables()["srs"]["bandwidth"]
    c_srs = max(r[0] for r in rows if r[1] <= c.n_rb)
    row = rows[c_srs]
    b_srs, b_hop = 0, 0
    if hop:
        b_srs = 1
        while b_srs < 3 and int(np.prod([row[2 + 2 * b] for b in range(1, b_srs + 1)])) < 4:
            b_srs += 1
    return L.SRSConfig(n_ports=ports, comb=comb, n_symbols=nsym, start_position=nsym - 1, repetition=1,
                       c_srs=c_srs, b_srs=b_srs, b_hop=b_hop, cyclic_shift=0)


def refsig(direction="downlink", bandwidth="20,30", mapping="A", start=2, length=12, dmrs_type=1, dmrs_len=1,
           add_pos=1, layers=2, enhanced=False, ptrs="1,2", csi_row=4, srs="1c2", cell_id=1, mcs=15,
           prbs=2, first_prb=0, seed=1):
    """Module 3: the reference signals of an NR slot (TS 38.211 7.4.1 / 6.4.1): RE map, overhead,
    TBS, DM-RS port parameters, and the PAPR of low-PAPR against Gold sequences."""
    t0 = time.time()
    bw, scs = (float(v) for v in str(bandwidth).split(","))
    c = L.Carrier(bandwidth_mhz=bw, scs_khz=scs)
    ns = c.symbols_per_slot
    dl = direction == "downlink"
    link = "downlink" if dl else "uplink"
    start, length, layers, cell_id = int(start), int(length), int(layers), int(cell_id)
    notes = []
    try:
        cfg = L.DMRSConfig(config_type=int(dmrs_type), length=int(dmrs_len), additional_position=int(add_pos),
                           enhanced=bool(enhanced))
        ok = L.supported_ports(cfg, link)
        if layers > len(ok):
            raise ValueError(f"this DM-RS carries at most {len(ok)} ports: choose double-symbol DM-RS, "
                             "type 2 or enhanced multiplexing for more layers")
        ports = tuple(ok[:layers])
        cw = L.codeword_layers(layers, link)      # 5 to 8 PDSCH layers: two codewords (TS 38.211 Table 7.3.1.3-1)
        srs_cfg = None if dl else _srs_option(c, srs, ns)
        if srs_cfg is not None and start + length > ns - srs_cfg.n_symbols:
            length = ns - srs_cfg.n_symbols - start
            notes.append(f"PUSCH shortened to {length} symbols to leave the SRS symbols free")
            if length < 1:
                raise ValueError("no symbols left for the PUSCH before the SRS")
        pt = None
        if dl and ptrs != "off":
            tl, kf = (int(v) for v in str(ptrs).split(","))
            pt = L.PTRSConfig(time_density=tl, frequency_density=kf)
        ch = L.SharedChannel(link=link, mapping=mapping, start_symbol=start, n_symbols=length, ports=ports,
                             dmrs=cfg, ptrs=pt, rnti=0x4601)
        dsyms = [lb + lp for lb in L.dmrs_positions(ch, ns) for lp in range(cfg.length)]
        csi = None
        if dl and int(csi_row) > 0:
            from propagon.link.tables import rs_tables
            spec = rs_tables()["csi_rs"]["rows"][int(csi_row) - 1]
            pick = _csi_symbols(spec, dsyms, start, ns)
            if pick is None:
                notes.append(f"CSI-RS row {csi_row} does not fit next to these DM-RS symbols")
            else:
                need = 1 + max(loc[0] for loc in spec["locations"])
                nbits = {1: 4, 2: 12, 4: 3}.get(int(csi_row), 6)
                bm = ("0" * nbits + "1" * need)[-nbits:]
                dens = max(d for d in spec["density"] if d >= 1)
                csi = L.csi_rs(c, L.CSIRSConfig(row=int(csi_row), bitmap=bm, l0=pick[0], l1=pick[1], density=dens,
                                                scrambling_id=cell_id))
        g = L.slot_grid(c, ch, cell_id=cell_id, reserved=None if csi is None else csi.re)
        s = L.srs(c, srs_cfg) if srs_cfg is not None else None
    except (ValueError, NotImplementedError) as e:
        return {"error": str(e)}
    params = L.dmrs_parameters(link, cfg.config_type)
    used = {params[p][0] for p in ports}
    k = g.kinds()
    kinds = np.zeros(k.shape, int)
    kinds[k == 1] = 1
    for lam in range(3):
        kinds[k == 2 + lam] = 2 + lam if lam in used else 7
    kinds[k == 5] = 5
    if csi is not None:
        kinds[csi.re] = 6
    if s is not None:
        kinds[s.re.any(axis=0)] = 8
    if dl:
        kinds[:, :start] = 9
    nshow = max(1, min(int(prbs), c.n_rb))
    f0 = max(0, min(int(first_prb), c.n_rb - nshow))
    shown = kinds[12 * f0:12 * (f0 + nshow)]
    names = {0: "empty", 1: "data", 2: "DM-RS, CDM group 0", 3: "DM-RS, CDM group 1", 4: "DM-RS, CDM group 2",
             5: "PT-RS", 6: "CSI-RS (data rate-matched around)", 7: "DM-RS group without data (other users' ports)",
             8: "SRS", 9: "control region (PDCCH), before the PDSCH"}
    counts = {int(v): int(np.count_nonzero(kinds == v)) for v in np.unique(kinds)}
    legend = [[v, names[v], counts[v]] for v in sorted(counts)]
    qm, R = L.mcs(int(mcs))
    tbs_cw = [g.tbs(qm, R, codeword=q) for q in range(len(cw))]
    tbs0 = sum(L.transport_block_size(qm, R, c.n_rb, n_symb=length, n_dmrs_prb=0, n_layers=v) for v in cw)
    alloc = c.n_rb * 12 * length
    lb0 = g.dmrs_symbols[0]
    table = []
    for j, p in enumerate(ports):
        lam, delta, wf, wt = params[p]
        table.append({"port": p + (1000 if dl else 0), "cdm": lam, "delta": delta, "wf": _sign_text(wf),
                      "wt": _sign_text(wt), "cinit": L.dmrs_cinit(0, lb0, cell_id, 0, 0, ns),
                      "re": int(np.count_nonzero(g.dmrs[j]))})
    # PAPR of one OFDM symbol: low-PAPR (SRS) and Gold QPSK (DM-RS) on comb 2, 64QAM data on all subcarriers
    rng = np.random.default_rng(int(seed))
    n_sc, over = c.n_sc, 4 * c.nfft
    bins = (np.arange(n_sc) - n_sc // 2) % over
    m = n_sc // 2
    papr = {"srs": [], "dmrs": [], "data": []}
    for _ in range(300):
        for key in papr:
            X = np.zeros(over, complex)
            if key == "srs":
                X[bins[0::2]] = L.low_papr_sequence(int(rng.integers(30)), 0, m, 2 * np.pi * int(rng.integers(8)) / 8)
            elif key == "dmrs":
                X[bins[0::2]] = L.qpsk_sequence(int(rng.integers(1 << 31)), m)
            else:
                X[bins] = L.modulate(L.random_bits(6 * n_sc, rng), "64qam")
            x = np.fft.ifft(X)
            p = np.abs(x) ** 2
            papr[key].append(10 * np.log10(p.max() / p.mean()))
    lv = np.round(np.arange(0, 13.01, 0.25), 2)
    ccdf = {key: [float(np.mean(np.asarray(v) > t)) for t in lv] for key, v in papr.items()}
    return {
        "version": L.__version__, "link": link,
        "grid": {"kinds": shown.tolist(), "first_prb": f0, "prbs": nshow, "symbols": ns},
        "legend": legend, "ports": table, "notes": notes,
        "kpi": {"data_re": g.n_data_re, "alloc_re": alloc, "overhead": round(100 * (1 - g.n_data_re / alloc), 1),
                "n_dmrs_prb": g.n_dmrs_prb, "dmrs_symbols": g.dmrs_symbols, "ptrs_symbols": g.ptrs_symbols,
                "beta_db": round(float(20 * np.log10(g.beta_dmrs)), 2), "nodata": g.cdm_groups_without_data,
                "tbs": sum(tbs_cw), "tbs_cw": tbs_cw, "cw_layers": list(cw), "tbs0": tbs0, "mcs": int(mcs), "qm": qm, "rate": round(float(R) * 1024, 1),
                "cinit": g.scrambling_cinit, "csi_re": 0 if csi is None else csi.n_re,
                "csi_ports": 0 if csi is None else len(csi.ports),
                "srs_re": 0 if s is None else int(np.count_nonzero(s.re.any(axis=0))),
                "srs_symbols": [] if s is None else s.symbols, "srs_k0": [] if s is None else [x[0] for x in s.k0],
                "length": length, "n_rb": c.n_rb, "layers": layers},
        "papr": {"levels": _f(lv, 2), "srs": ccdf["srs"], "dmrs": ccdf["dmrs"], "data": ccdf["data"],
                 "median": {key: round(float(np.median(v)), 2) for key, v in papr.items()}},
        "ms": int(1000 * (time.time() - t0)),
    }


# ---------------------------------------------------------------------------------------------
# Module 4: receivers (channel estimation from the DM-RS, MIMO detection)
# ---------------------------------------------------------------------------------------------
_MIMO = {"1x2": (1, 2), "2x2": (2, 2), "2x4": (2, 4), "4x4": (4, 4)}


def receivers(what="estimation", channel="TDL-C", ds_ns=300.0, speed_kmh=30.0, mimo="1x2", bandwidth="10,30",
              dmrs_type=1, add_pos=1, mcs=11, detector="mmse", blocks=10, show_snr=10.0, seed=1):
    """Module 4: channel estimation from the DM-RS (LS and LMMSE) and, for ``what="link"``, the
    coded BLER with perfect and estimated channels and the chosen MIMO detector."""
    t0 = time.time()
    bw, scs = (float(v) for v in str(bandwidth).split(","))
    c = L.Carrier(bandwidth_mhz=bw, scs_khz=scs)
    v, nrx = _MIMO[str(mimo)]
    seed, blocks = int(seed), max(4, int(blocks))
    try:
        cfg = L.DMRSConfig(config_type=int(dmrs_type), additional_position=int(add_pos))
        ok = L.supported_ports(cfg)
        ports = tuple(ok[:v])
        pdsch = L.SharedChannel(ports=ports, dmrs=cfg, start_symbol=2)
        sg = L.slot_grid(c, pdsch)
    except (ValueError, NotImplementedError) as e:
        return {"error": str(e)}
    sp = float(speed_kmh) / 3.6
    tdl = cdl.TDL.from_3gpp(channel.split("-")[1], delay_spread=float(ds_ns) * 1e-9)
    times = L.channel_times(c, 1)

    def factory(r):
        return tdl.channel(fc=3.5e9, speed=sp, times=times, n_rx=nrx, n_tx=v, rng=r)

    snr_e = np.arange(-5.0, 35.1, 5.0)
    keep = int(np.argmin(np.abs(snr_e - float(show_snr))))
    er = L.run_estimation(c, pdsch, snr_e, channel_factory=factory, n_drops=4, rng=seed, keep=keep)
    # one OFDM symbol between the DM-RS occasions: true and estimated channel, rx 0, layer 0
    occ = sg.dmrs_symbols
    l_show = (occ[0] + occ[-1]) // 2 if len(occ) > 1 else min(occ[0] + 3, c.symbols_per_slot - 1)
    k_lo, k_hi = 12 * sg.rb[0], 12 * (sg.rb[0] + sg.rb[1])
    kk = np.arange(k_lo, k_hi)
    db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-6))   # noqa: E731
    Ht = er.last["H"][l_show, k_lo:k_hi, 0, 0]
    snap = {"k": kk.tolist(), "true": _f(db(Ht), 2), "symbol": int(l_show), "snr": float(snr_e[keep])}
    for m in ("ls", "lmmse"):
        snap[m] = _f(db(er.last[m].H[l_show, k_lo:k_hi, 0, 0]), 2)
    pil = er.last["ls"].pilots[0]
    o = int(np.argmin(np.abs(pil["l"] - l_show)))
    snap["pilots"] = {"k": _f(pil["k"], 1), "db": _f(db(pil["h"][0, o]), 2), "occasion": _f([pil["l"][o]], 1)}
    out = {"version": L.__version__, "what": what, "layers": v, "rx": nrx,
           "carrier": {"n_rb": c.n_rb, "bw": bw, "scs": scs},
           "dmrs": {"symbols": occ, "n_dmrs_prb": sg.n_dmrs_prb, "ports": [1000 + p for p in ports],
                    "beta_db": round(float(20 * np.log10(sg.beta_dmrs)), 2)},
           "est": {"snr": _f(snr_e, 1), "ls": _sig(10 * np.log10(er.nmse["ls"])),
                   "lmmse": _sig(10 * np.log10(er.nmse["lmmse"])),
                   "ls_pred": _sig(10 * np.log10(er.predicted["ls"])),
                   "lmmse_pred": _sig(10 * np.log10(er.predicted["lmmse"])),
                   "n0_ratio": _f(er.n0_ratio, 3)},
           "snap": snap}
    if what == "link":
        qm, R = L.mcs(int(mcs))
        if detector == "ml" and (2 ** qm) ** v > 4096:
            return {"error": f"Maximum likelihood would test {(2 ** qm) ** v:,} symbol combinations per resource "
                             f"element ({2 ** qm} points, {v} layers): too slow in the browser. Pick K-best "
                             "(close to ML) or fewer layers or a lower MCS."}
        se = qm * float(R)
        # around the waterfall: Shannon threshold per layer, power split over the layers, array gain
        s0 = 10 * np.log10(2 ** se - 1) + 10 * np.log10(v) - 10 * np.log10(nrx / v if nrx > v else 1)
        snr = np.round(np.arange(np.floor(s0) - 1, np.floor(s0) + 3.5 + 1e-9, 0.5), 1)
        curves = {}
        info = None
        for est in ("perfect", "ls", "lmmse"):
            try:
                r = L.run_coded(c, int(mcs), "qam64", snr, channel_factory=factory, n_blocks=blocks, pdsch=pdsch,
                                rng=np.random.default_rng([seed, 7]), estimator=est, detector=detector,
                                target_errors=max(3, blocks // 3))
            except (ValueError, NotImplementedError) as e:
                return {"error": str(e)}
            curves[est] = {"bler": _f(r.bler, 4), "tput": _f(r.throughput_mbps, 3), "blocks": r.blocks.tolist(),
                           "nmse": None if r.nmse is None else _sig(10 * np.log10(r.nmse))}
            info = r
        out["link"] = {"snr": _f(snr, 1), "curves": curves, "tbs": info.tbs, "qm": qm, "rate": round(float(R) * 1024, 1),
                       "G": info.G, "code_blocks": info.code_blocks, "detector": detector, "mcs": int(mcs),
                       "peak": round(info.tbs / (1e-3 / (scs / 15)) / 1e6, 2)}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


_RECEIVERS = {"lmmse": "lmmse", "ls": "ls", "perfect": "perfect"}


def validation(req="8.2.1.2-1:0", n_tb=20, receiver="lmmse", seed=1):
    """Module 5: one PUSCH performance requirement of TS 38.104 (Tables 8.2.1.2-x), simulated
    live: the FRC recomputed, the HARQ throughput over the Annex G channel from 6 dB below the
    required SNR up to it, the SNR where it reaches the required fraction and the margin."""
    from propagon.link import conformance as V

    t0 = time.time()
    table, i = str(req).split(":")
    r = V.pusch_requirements(table)[int(i)]
    if r.frc_mismatch:
        return {"error": r.frc_mismatch}
    n_tb = int(min(max(int(n_tb), 4), 200))
    car, ch = V.pusch_slot(r)
    snr = np.round(r.snr_db + np.arange(-6.0, 0.01, 1.0), 2)
    res = V.run_harq(car, ch, r.frc.qm, r.frc.rate, snr, channel=r.channel, n_rx=r.n_rx, n_tb=n_tb,
                     estimator=_RECEIVERS.get(str(receiver), "lmmse"), rng=np.random.default_rng([int(seed), 5]))
    frac = r.fraction / 100
    s = res.snr_at(frac)
    at = float(res.throughput[-1])
    chk = V.check_frc(r.frc)
    f = r.frc
    return {"version": L.__version__, "req": r.as_dict(),
            "frc": {"name": f.name, "table": f.table, "layers": f.layers, "n_rb": f.n_rb, "scs": f.scs_khz,
                    "symbols": f.n_symbols, "dmrs_symbols": f.n_dmrs_symbols, "qm": f.qm, "rate": f.code_rate_1024,
                    "check": {k: [int(a), int(b)] for k, (a, b) in chk.items() if a is not None},
                    "notes": [list(n) for n in f.notes]},
            "snr": _f(snr, 2), "tput": _f(res.throughput, 4), "bler1": _f(res.bler_first, 4),
            "resid": _f(res.residual_bler, 4), "tx": _f(res.transmissions, 3),
            "crossing": None if np.isnan(s) else (None if s == -np.inf else round(float(s), 2)),
            "below": bool(s == -np.inf), "margin": None if not np.isfinite(s) else round(float(r.snr_db - s), 2),
            "at_req": round(at, 4), "passed": bool(at >= frac), "fraction": r.fraction,
            "tbs": res.tbs, "G": res.G, "code_blocks": res.code_blocks, "n_tb": n_tb, "receiver": str(receiver),
            "doppler": res.settings["max_doppler_hz"], "ms": int(1000 * (time.time() - t0))}


# --- Link 1.1 (Link 2.0 module 1): MIMO precoding with the TS 38.214 codebooks ---------------------
_PC_PANEL = {"4": (1, 2), "8": (1, 4), "16": (2, 4), "32": (2, 8)}     # gNB rows x columns, cross-polarised
_PC_UE = {"2": 1, "4": 2}                                                # UE cross-polarised pairs
_PC_NAME = {"identity": "No precoding", "type1": "Type I wideband", "type1sb": "Type I subband",
            "type2": "Type II", "etype2": "Enhanced Type II", "svd": "SVD per PRG"}
_PC_FC = 3.5e9


def _pc_setup(ports, ue, channel):
    rows, cols = _PC_PANEL[str(ports)]
    tx = pg.AntennaArray(rows=rows, cols=cols, polarization="X", element="3gpp")
    rx = pg.AntennaArray(rows=1, cols=_PC_UE[str(ue)], polarization="X")
    name, ds = str(channel).split(",")
    model = cdl.CDL.from_3gpp(name.split("-")[1], delay_spread=float(ds) * 1e-9)
    return tx, rx, model


def _pc_schemes(pn, sb, pc):
    n1n2, P = (pn.n1, pn.n2), pn.ports
    pc = int(pc)
    if P == 4:
        pc = min(pc, 2)                       # paramCombination 3 to 8 need more than 4 ports
    elif P < 32:
        pc = min(pc, 6)                       # 7 and 8 need 32 ports
    cfg = {"identity": L.CSIConfig(codebook="identity"),
           "type1": L.CSIConfig(codebook="type1", n1n2=n1n2),
           "type1sb": L.CSIConfig(codebook="type1", n1n2=n1n2, subband_size=sb),
           "type2": L.CSIConfig(codebook="type2", n1n2=n1n2, subband_size=sb),
           "etype2": L.CSIConfig(codebook="etype2", n1n2=n1n2, subband_size=sb, param_combination=pc),
           "svd": L.CSIConfig(codebook="svd")}
    return cfg, pc


def _pc_prb_channel(ch, car, perm):
    """Channel at the middle subcarrier of every PRB for each snapshot: (T, n_prb, n_rx, P), CSI-RS port order."""
    from propagon.link import channel as _ch
    f = car.subcarrier_frequencies()[6::12]
    tau = _ch._delays(ch)                                              # (T, paths)
    E = np.exp(-2j * np.pi * f[None, :, None] * tau[:, None, :])
    return np.einsum("trup,tkp->tkru", np.asarray(ch.coeff), E)[..., perm]


def _pc_pattern(tx, perm, w, zod):
    """Radiated power of port weights ``w`` (CSI-RS port order) along an azimuth cut at zenith ``zod``."""
    from propagon.geometry import unit_vector
    arr = tx.with_fc(_PC_FC)
    az = np.arange(-180.0, 180.1, 2.0)
    d = unit_vector(np.deg2rad(zod), np.deg2rad(az))
    ft, fp = arr.field_gcs(d, (0.0, 0.0, 0.0))
    a = np.exp(2j * np.pi * _PC_FC / 299792458.0 * d @ arr.positions_gcs((0.0, 0.0, 0.0)).T)
    we = np.zeros(arr.n_elements, complex)
    we[perm] = w / np.linalg.norm(w)
    g = np.abs((ft * a) @ we) ** 2 + np.abs((fp * a) @ we) ** 2
    return az, 10 * np.log10(np.maximum(g / g.max(), 1e-4))


def _pc_summary(key, rep):
    i1 = rep.i1
    if key.startswith("type1"):
        i2 = [int(x) for x in np.ravel(rep.i2)]
        return f"i1 = ({i1['i11']}, {i1['i12']}, {i1['i13']}), i2 = {i2[0] if len(set(i2)) == 1 else i2}"
    if key == "type2":
        return "beams (n1, n2) = " + " ".join(f"({a},{b})" for a, b in zip(i1["n1"], i1["n2"]))
    if key == "etype2":
        nz = [int(x) for x in np.asarray(i1["bitmap"]).reshape(rep.layers, -1).sum(axis=1)]
        return f"L = {i1['L']}, M = {i1['M']}, K0 = {i1['K0']}, coefficients per layer {nz}"
    return ""


def precoding(what="compare", ports="16", ue="4", channel="CDL-C,300", speed_kmh=30.0, snr_db=20.0, subband=4,
              param_combination=6, delay=2, layers=2, mcs=20, blocks=8, drops=4, seed=1):
    """Link 1.1 (Link 2.0 module 1): the CSI codebooks of TS 38.214 5.2.2.2 on a CDL channel.

    ``what="compare"``: spectral efficiency of each scheme at its best rank against SNR (the UE
    picks rank and PMI at every SNR), the beam each one forms, and how the rate decays as the
    report ages.  ``what="link"``: the coded link (LDPC, LMMSE estimation, MMSE detection) with
    the precoder of each report, measured ``delay`` slots before the data.
    """
    t0 = time.time()
    car = L.Carrier(scs_khz=30, n_rb=24)
    tx, rx, model = _pc_setup(ports, ue, channel)
    perm = L.port_order(tx)
    pn = L.precoding.array_panel(tx)
    P, n_rx = pn.ports, rx.n_ports
    sb = int(subband)
    cfgs, pc = _pc_schemes(pn, sb, param_combination)
    sp = float(speed_kmh) / 3.6
    seed, drops = int(seed), int(min(max(int(drops), 1), 16))
    D = 16                                                             # CSI ageing: 16 slots = 8 ms
    rng = np.random.default_rng([seed, 11])
    times = L.channel_times(car, D + 1)[::car.symbols_per_slot]       # first symbol of each slot
    Hs = [_pc_prb_channel(model.channel(_PC_FC, tx_array=tx, rx_array=rx, rng=rng, speed=sp, times=times), car, perm)
          for _ in range(drops)]
    # unit mean gain per antenna pair at the measurement, as run_coded normalises each slot: the
    # SNR is per receive antenna for the power of one transmit antenna (the precoders sum to 1)
    Hs = [H / np.sqrt(np.mean(np.abs(H[0]) ** 2)) for H in Hs]
    n_prb = car.n_rb
    s_sel = float(snr_db)
    n0 = 10 ** (-s_sel / 10)
    keys = list(cfgs)
    # spectral efficiency at the best rank against SNR: the UE picks rank and PMI at every SNR
    if what == "compare":
        grid = np.arange(-5.0, 30.1, 5.0)
        curve = {k: {"se": np.zeros(grid.size), "rank": np.zeros(grid.size)} for k in keys}
        for H in Hs:
            for i, s in enumerate(grid):
                for k in keys:
                    rr = L.select_rank(H[0], 10 ** (-s / 10), cfgs[k])
                    curve[k]["se"][i] += rr.report.rate / n_prb / drops
                    curve[k]["rank"][i] += rr.rank / drops
        se_curve = {"snr": _f(grid, 1), "se": {k: _f(c["se"], 3) for k, c in curve.items()},
                    "rank": {k: _f(c["rank"], 2) for k, c in curve.items()}}
    # reports at the chosen SNR: rank, rate, bits, and how the rate decays as the report ages,
    # against the ideal precoder (unquantised SVD per PRG at its best rank) on the same channel
    ideal = np.zeros(D + 1)
    for H in Hs:
        ideal += np.array([L.select_rank(H[d], n0, cfgs["svd"]).report.rate / n_prb for d in range(D + 1)])
    tab, age, reps0 = {}, {}, {}
    for k in keys:
        se, rk, bits, a = 0.0, 0.0, 0.0, np.zeros(D + 1)
        for j, H in enumerate(Hs):
            rr = L.select_rank(H[0], n0, cfgs[k])
            W = rr.report.per_prb()
            a += np.array([L.rate(H[d], W, n0).mean() for d in range(D + 1)])
            se += rr.report.rate / n_prb
            rk += rr.rank
            bits += rr.report.bits
            if j == 0:
                reps0[k] = rr.report
        tab[k] = {"name": _PC_NAME[k], "rank": round(rk / drops, 2), "se": round(se / drops, 3),
                  "bits": round(bits / drops, 1), "report": _pc_summary(k, reps0[k])}
        age[k] = _f(100 * a / ideal, 2)
    for k in keys:
        tab[k]["pct"] = round(100 * tab[k]["se"] / tab["svd"]["se"], 1)
        tab[k]["aged"] = age[k][-1]
    zod = float(model.mean("zod"))
    beams = {}
    for k in ("type1", "type2", "etype2", "svd"):
        az, g = _pc_pattern(tx, perm, reps0[k].per_prb()[0, :, 0], zod)
        beams[k] = _f(g, 2)
    pw = np.asarray(model.powers_db, float)
    out = {"version": L.__version__, "what": what, "ports": P, "rx": n_rx,
           "panel": {"n1": pn.n1, "n2": pn.n2, "o1": pn.o1, "o2": pn.o2},
           "pc": pc, "pc_row": next(r for r in L.precoding.csi_tables()["etype2_param"] if r[0] == pc),
           "subband": sb, "n_prb": n_prb, "snr": s_sel, "keys": keys, "names": _PC_NAME, "table": tab,
           "age": {"slots": list(range(D + 1)), "ms": _f(np.arange(D + 1) * 0.5, 2), "se": age},
           "fd": round(sp * _PC_FC / 299792458.0, 1),
           "beam": {"az": _f(az, 1), "zod": round(zod, 1), "g": beams,
                    "clusters": {"aod": _f(model.aod, 1), "db": _f(pw - pw.max(), 2)}},
           "type1_size": int(L.type1_codebook(pn, 1).size)}
    if what == "compare":
        out["curve"] = se_curve
    if what == "link":
        v = int(min(int(layers), n_rx, P))
        qm, R = L.mcs(int(mcs))
        cfg = L.DMRSConfig(config_type=1, additional_position=1)
        pdsch = L.SharedChannel(ports=tuple(L.supported_ports(cfg)[:v]), dmrs=cfg, start_symbol=2)
        # SNR grid: from where the unquantised SVD precoder's capacity meets the MCS rate
        fine = np.arange(-10.0, 45.1, 1.0)
        svd = np.zeros(fine.size)
        for H in Hs:
            W = L.svd_precoder(H[0], v, L.subbands(n_prb, 4)).per_prb()
            svd += np.array([L.rate(H[0], W, 10 ** (-s / 10)).mean() for s in fine])
        s0 = float(fine[np.argmax(svd / drops >= v * qm * R)]) if np.any(svd / drops >= v * qm * R) else 30.0
        snr = np.round(s0 + 1.0 + 1.5 * np.arange(8), 1)
        d = int(min(max(int(delay), 0), 16))
        blocks = int(min(max(int(blocks), 4), 100))
        link_keys = [k for k in ("type1", "type2", "etype2", "svd") if not (k == "type2" and v > 2)]
        curves = {}
        info = None
        for k in link_keys:
            csi = L.CSIConfig(**{**cfgs[k].__dict__, "delay": d, "snr_db": float(snr[len(snr) // 2]),
                                 "port_order": tuple(int(x) for x in perm)})

            def factory(r):
                return model.channel(_PC_FC, tx_array=tx, rx_array=rx, rng=r, speed=sp, times=L.channel_times(car, d + 1))
            try:
                r = L.run_coded(car, int(mcs), "qam64", snr, channel_factory=factory, n_blocks=blocks, pdsch=pdsch,
                                rng=np.random.default_rng([seed, 13]), estimator="lmmse", csi=csi,
                                target_errors=max(3, blocks // 2))
            except (ValueError, NotImplementedError) as e:
                return {"error": str(e)}
            curves[k] = {"bler": _f(r.bler, 4), "tput": _f(r.throughput_mbps, 3), "blocks": r.blocks.tolist(),
                         "bits": r.pmi_bits, "nmse": None if r.nmse is None else _sig(10 * np.log10(r.nmse))}
            info = r
        out["link"] = {"snr": _f(snr, 1), "keys": link_keys, "curves": curves, "layers": v, "mcs": int(mcs), "qm": qm,
                       "rate": round(float(R) * 1024, 1), "tbs": info.tbs, "delay": d, "s0": s0,
                       "peak": round(info.tbs / 0.5e-3 / 1e6, 2)}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --- Link 1.2: beam management ------------------------------------------------------------------
_BM_PANEL = {"4x4": (4, 4), "8x8": (8, 8), "8x16": (8, 16)}         # gNB rows x columns, V-pol 3GPP element
_BM_UE = {"1x2": (1, 2), "1x4": (1, 4), "2x4": (2, 4)}
_BM_SSB = {"8": (8, 1), "16": (8, 2), "32": (16, 2), "64": (16, 4)}  # SSB beams: azimuth x elevation
_BM_NAME = {"p1": "P1: SSB beam", "p2": "P1 + P2: CSI-RS beam", "p3": "P1 + P2 + P3: UE beam refined",
            "exhaustive": "Exhaustive search", "optimum": "Digital optimum"}
_BM_SEARCH = {"15": (15.0, 8, 3.5e9, "A"), "30": (30.0, 8, 3.5e9, "C"), "120": (120.0, 64, 28e9, "D")}


def _bm_arrays(panel, ue, fc):
    pr, pc = _BM_PANEL[str(panel)]
    ur, uc = _BM_UE[str(ue)]
    return (pg.AntennaArray(rows=pr, cols=pc, polarization="V", element="3gpp", fc=fc),
            pg.AntennaArray(rows=ur, cols=uc, polarization="V", fc=fc))


def _bm_model(channel, rng):
    name, ds = str(channel).split(",")
    return cdl.CDL.from_3gpp(name.split("-")[1], delay_spread=float(ds) * 1e-9).scale_angles(
        mean_aod=float(rng.uniform(-50, 50)), mean_zod=float(rng.uniform(95, 110)),
        mean_aoa=float(rng.uniform(-60, 60)), mean_zoa=90.0)


def _bm_cut(arr, fc, W, zen):
    az = np.arange(-90.0, 90.1, 1.0)
    g = L.beam_gain(arr, fc, W, zen, az)
    return az, 10 * np.log10(np.maximum(g, 1e-3))


def _bm_sweep(fc, panel, ue, ssb, ssb_sub, channel, snr_db, refine, ue_beams, drops, seed):
    from propagon.link import beams as B
    tx, rx = _bm_arrays(panel, ue, fc)
    na, ne = _BM_SSB[str(ssb)]
    sub = None if ssb_sub == "full" else tuple(int(x) for x in str(ssb_sub).split("x"))
    if sub is not None and (sub[0] > tx.rows or sub[1] > tx.cols):
        return {"error": f"the SSB sub-array {ssb_sub} is larger than the {panel} panel"}
    cb_ssb = L.grid_beams(tx, fc, na, ne, (-60, 60), (90, 120), active=sub)
    narrow = L.grid_beams(tx, fc, 2 * tx.cols, tx.rows, (-60, 60), (80, 130))
    cb_ue = L.grid_beams(rx, fc, int(ue_beams), 1, (-90, 90))
    refine = int(min(max(int(refine), 1), narrow.n_beams))
    drops = int(min(max(int(drops), 1), 60))
    rng = np.random.default_rng([seed, 21])
    snrs = float(snr_db) + np.arange(-15.0, 10.1, 5.0)
    keys = list(_BM_NAME)
    gains = {k: np.zeros((drops, snrs.size)) for k in keys}
    first = None
    i0 = int(np.argmin(np.abs(snrs - float(snr_db))))
    for d in range(drops):
        m = _bm_model(channel, rng)
        ch = m.channel(fc, tx_array=tx, rx_array=rx, rng=rng)
        for j, s in enumerate(snrs):
            r = L.beam_management(ch, cb_ssb, narrow, cb_ue, snr_db=float(s), refine=refine, rng=rng)
            for k in keys:
                gains[k][d, j] = r.gain_db[k]
            if d == 0 and j == i0:
                first, model0 = r, m
    r = first
    zen = float(cb_ssb.zenith[r.choice["ssb"]])
    az, g_ssb = _bm_cut(tx, fc, cb_ssb.weights[:, r.choice["ssb"]], zen)
    _, g_csi = _bm_cut(tx, fc, narrow.weights[:, r.choice["csirs"]], float(narrow.zenith[r.choice["csirs"]]))
    _, g_ue = _bm_cut(rx, fc, cb_ue.weights[:, r.choice["ue_p3"]], 90.0)
    pw = np.asarray(model0.powers_db, float)
    t_ssb = L.ssb_times("D", fc / 1e9)
    n_ssb = cb_ssb.n_beams
    t_burst = float(t_ssb[n_ssb - 1]) + 4 * (1e-3 / 8 / 14)          # end of the last SSB used (120 kHz)
    q = cb_ue.n_beams
    loss = {k: _f(np.sort(gains["exhaustive"][:, i0] - gains[k][:, i0]), 2) for k in ("p1", "p2", "p3")}
    rep = r.report
    return {"keys": keys, "names": _BM_NAME, "snr": _f(snrs, 1), "i0": i0,
            "mean": {k: _f(gains[k].mean(axis=0), 2) for k in keys}, "loss": loss,
            "rsrp_ssb": [_f(row, 1) for row in r.rsrp_ssb], "choice": r.choice,
            "ssb_dirs": {"az": _f(cb_ssb.azimuth, 1), "zen": _f(cb_ssb.zenith, 1)},
            "pattern": {"az": _f(az, 1), "ssb": _f(g_ssb, 2), "csirs": _f(g_csi, 2), "ue": _f(g_ue, 2),
                        "zen": round(zen, 1), "clusters": {"aod": _f(model0.aod, 1), "db": _f(pw - pw.max(), 2)}},
            "resources": r.resources, "p1_ms": round(1e3 * ((q - 1) * 20e-3 + t_burst), 1),
            "burst_ms": round(1e3 * t_burst, 3), "n_ssb": n_ssb, "n_narrow": narrow.n_beams, "n_ue": q,
            "elements": tx.n_elements, "ue_elements": rx.n_elements, "drops": drops,
            "report": {"indices": [int(x) for x in rep.indices], "code": rep.rsrp_code,
                       "diff": [int(x) for x in rep.diff_codes], "dbm": _f(rep.rsrp_dbm, 1), "bits": rep.bits,
                       "beams": [int(r.choice["candidates"][i]) for i in rep.indices],
                       "az": [round(float(narrow.azimuth[r.choice["candidates"][i]]), 1) for i in rep.indices],
                       "zen": [round(float(narrow.zenith[r.choice["candidates"][i]]), 1) for i in rep.indices]},
            "gain_db": {k: round(v, 2) for k, v in r.gain_db.items()},
            "noise_dbm": round(B.noise_dbm_per_re(120.0, 10.0), 1)}


def _bm_search(scs, channel, n_rx, cfo, trials, shot_snr, seed):
    from propagon.link import ssb as S
    scs_khz, l_max, fc, case = _BM_SEARCH[str(scs)]
    model = None if channel == "AWGN" else cdl.TDL.from_3gpp(channel.split(",")[0].split("-")[1],
                                                             delay_spread=float(channel.split(",")[1]) * 1e-9)
    trials = int(min(max(int(trials), 5), 400))
    snrs = np.arange(-15.0, 3.1, 3.0)
    st = L.run_cell_search(snrs, trials=trials, scs_khz=scs_khz, channel=model, n_rx=int(n_rx), fc=fc,
                           cfo=float(cfo), l_max=l_max, rng=np.random.default_rng([seed, 31]))
    # one received block, step by step
    rng = np.random.default_rng([seed, 32])
    nid, issb, sfn = int(rng.integers(0, 1008)), int(rng.integers(0, l_max)), int(rng.integers(0, 1024))
    sent = {"k_ssb": int(rng.integers(0, 16)), "coreset_zero": int(rng.integers(0, 16)),
            "search_space_zero": int(rng.integers(0, 16))}
    mib = L.mib_encode(sfn=sfn, **sent)
    bits = L.pbch_encode(mib, nid, sfn, 0, l_max, issb)
    x, car, k0 = L.ssb_waveform(nid, scs_khz, 2, issb, l_max, 0, bits)
    y = np.repeat(x[None], int(n_rx), axis=0) if model is None else L.apply_channel_time(
        x[None], model.channel(fc, n_rx=int(n_rx), n_tx=1, rng=rng), car.sample_rate)
    off = int(rng.integers(0, car.nfft))
    eps = float(rng.uniform(-cfo, cfo)) * car.scs if cfo else 0.0
    y = np.concatenate([np.zeros((y.shape[0], off)), y, np.zeros((y.shape[0], car.nfft))], axis=1)
    y = y * np.exp(2j * np.pi * eps * np.arange(y.shape[1]) / car.sample_rate)[None]
    y = L.awgn(y, float(shot_snr), rng=rng)
    res = L.cell_search(y, car, k0, l_max)
    # PSS metric per sample (the same normalised correlation the search uses), max per 8 samples
    reps = S._pss_replicas(car.nfft, tuple(int(b) for b in car.fft_bins()[k0:k0 + 240][56:183]))
    c1, c2 = S._correlate(y, reps)
    energy = np.convolve(np.sum(np.abs(y) ** 2, axis=0), np.ones(car.nfft), mode="valid")
    met = (np.sum(np.abs(c1) ** 2, axis=1) + np.sum(np.abs(c2) ** 2, axis=1)) / np.maximum(energy, 1e-30)
    blk = 8
    T = met.shape[1] // blk * blk
    pss_t = met[:, :T].reshape(3, -1, blk).max(axis=2)
    t_us = (np.arange(pss_t.shape[1]) * blk) / car.sample_rate * 1e6
    t_ssb = L.ssb_times(case, fc / 1e9)
    mib_out = res.pbch.mib() if bool(res.pbch.crc_ok) else None
    return {"snr": _f(snrs, 1), "rates": {k: _f(getattr(st, k), 3) for k in ("cell_id", "timing", "ssb_index", "pbch", "success")},
            "cfo_err": _f(st.cfo_error_hz / 1e3, 2), "trials": trials, "l_max": l_max, "case": case, "scs": scs_khz,
            "shot": {"snr": float(shot_snr), "true": {"cell": nid, "n1": nid // 3, "n2": nid % 3, "ssb": issb, "sfn": sfn,
                                                      "timing": off + int(car.symbol_starts(1)[2]) + car.cp_samples(1),
                                                      "cfo_khz": round(eps / 1e3, 2), "mib": sent},
                     "found": {"cell": res.n_id_cell, "n1": res.n_id1, "n2": res.n_id2, "ssb": res.ssb_index,
                               "timing": res.timing, "cfo_khz": round(res.cfo_hz / 1e3, 2),
                               "crc": bool(res.pbch.crc_ok), "mib": mib_out},
                     "pss": {"t_us": _f(t_us, 2), "m": [_f(v, 4) for v in pss_t]},
                     "sss": _f(res.sss_metric / max(float(np.max(res.sss_metric)), 1e-30), 4),
                     "dmrs": _f(res.dmrs_metric / max(float(np.max(res.dmrs_metric)), 1e-30), 4)},
            "positions": {"ms": _f(t_ssb * 1e3, 4), "n": int(t_ssb.size)}, "fs_mhz": round(car.sample_rate / 1e6, 3)}


def _bm_hybrid(fc, panel, ue, channel, streams, rf, bits, snr_db, drops, seed):
    from propagon.link import beams as B
    tx, rx = _bm_arrays(panel, ue, fc)
    ns = int(streams)
    S, U = tx.n_elements, rx.n_elements
    if ns > U:
        return {"error": f"{ns} streams need at least {ns} UE antennas"}
    nrf = int(min(max(int(rf), ns), 16))
    pb = None if str(bits) == "none" else int(bits)
    dt = L.grid_beams(tx, fc, 2 * tx.cols, 2 * tx.rows, (-60, 60), (80, 130))
    dr = L.grid_beams(rx, fc, 4 * rx.cols, 2 * rx.rows if rx.rows > 1 else 1, (-90, 90), (45, 135))
    snrs = np.arange(-30.0, 10.1, 5.0)
    rng = np.random.default_rng([seed, 41])
    f = (np.arange(32) - 16) * 3.125e6                       # 100 MHz, 32 samples
    drops = int(min(max(int(drops), 1), 40))
    sub_ok = S % nrf == 0
    keys = ["digital", "omp", "beams"] + (["subarray"] if sub_ok else []) + (["omp_q"] if pb is not None else [])
    se = {k: np.zeros(snrs.size) for k in keys}
    rf_list = [r for r in (1, 2, 3, 4, 6, 8, 12, 16) if ns <= r <= max(nrf, 8)]
    rf_sub = [r for r in rf_list if S % r == 0]
    bit_list = [1, 2, 3, 4, 5, 6]
    s0 = float(snr_db)
    by_rf = {"omp": np.zeros(len(rf_list)), "subarray": np.zeros(len(rf_sub))}
    by_bits = np.zeros(len(bit_list))
    dig0 = dig_sw = 0.0
    first = None
    for d in range(drops):
        m = _bm_model(channel, rng)
        H = B.channel_freq(m.channel(fc, tx_array=tx, rx_array=rx, rng=rng), f)[0]
        H = H / np.sqrt(np.mean(np.abs(H) ** 2))
        F, W = L.svd_beamforming(H, ns)
        se["digital"] += L.spectral_efficiency(H, F, W, snrs)
        dig0 += L.spectral_efficiency(H, F, W, [s0])[0]
        h_omp = L.hybrid_precoding(H, ns, nrf, dt, dr, method="omp")
        se["omp"] += L.spectral_efficiency(H, h_omp.F, h_omp.W, snrs)
        h = L.hybrid_precoding(H, ns, max(ns, min(nrf, U)), dt, dr, method="beams")
        se["beams"] += L.spectral_efficiency(H, h.F, h.W, snrs)
        if sub_ok:
            h = L.hybrid_precoding(H, ns, nrf, method="subarray")
            se["subarray"] += L.spectral_efficiency(H, h.F, h.W, snrs)
        if pb is not None:
            h = L.hybrid_precoding(H, ns, nrf, dt, dr, method="omp", phase_bits=pb)
            se["omp_q"] += L.spectral_efficiency(H, h.F, h.W, snrs)
        if d < min(drops, 4):                                 # RF-chain and phase-bit sweeps on a few drops
            dig_sw += L.spectral_efficiency(H, F, W, [s0])[0]
            for i, r in enumerate(rf_list):
                h = L.hybrid_precoding(H, ns, r, dt, dr, method="omp")
                by_rf["omp"][i] += L.spectral_efficiency(H, h.F, h.W, [s0])[0]
            for i, r in enumerate(rf_sub):
                h = L.hybrid_precoding(H, ns, r, method="subarray")
                by_rf["subarray"][i] += L.spectral_efficiency(H, h.F, h.W, [s0])[0]
            for i, b in enumerate(bit_list):
                h = L.hybrid_precoding(H, ns, nrf, dt, dr, method="omp", phase_bits=b)
                by_bits[i] += L.spectral_efficiency(H, h.F, h.W, [s0])[0]
        if d == 0:
            first, model0 = h_omp, m
    nsw = min(drops, 4)
    zen = float(np.mean(model0.zod))
    az = np.arange(-90.0, 90.1, 1.0)
    pats = [_f(10 * np.log10(np.maximum(L.beam_gain(tx, fc, first.F_rf[:, i], zen, az)[:, 0], 1e-3)), 2)
            for i in range(first.F_rf.shape[1])]
    pw = np.asarray(model0.powers_db, float)
    names = {"digital": f"Fully digital ({S} x {U} RF chains)", "omp": f"OMP, {nrf} RF chains",
             "beams": f"Best swept beams, {max(ns, min(nrf, U))} RF chains", "subarray": f"Sub-connected, {nrf} RF chains",
             "omp_q": f"OMP, {nrf} RF chains, {pb}-bit phase shifters"}
    return {"keys": keys, "names": names, "snr": _f(snrs, 1), "se": {k: _f(v / drops, 3) for k, v in se.items()},
            "rf": {"omp": rf_list, "sub": rf_sub, "se_omp": _f(by_rf["omp"] / nsw, 3), "se_sub": _f(by_rf["subarray"] / nsw, 3),
                   "digital": round(float(dig_sw / min(drops, 4)), 3), "digital_all": round(float(dig0 / drops), 3)},
            "bits": {"b": bit_list, "se": _f(by_bits / nsw, 3),
                     "unq": round(float(by_rf["omp"][rf_list.index(nrf)] / nsw), 3) if nrf in rf_list else None},
            "pattern": {"az": _f(az, 1), "beams": pats, "zen": round(zen, 1),
                        "clusters": {"aod": _f(model0.aod, 1), "db": _f(pw - pw.max(), 2)}},
            "s0": s0, "ns": ns, "nrf": nrf, "pb": pb, "elements": S, "ue_elements": U, "drops": drops, "nsw": nsw,
            "dict": [dt.n_beams, dr.n_beams]}


def _bm_nearfield(elements, nf_fc_ghz, distance, angle, oversample, seed):
    from propagon.link import beams as B
    N = int(elements)
    fc = float(nf_fc_ghz) * 1e9
    lam = B.C0 / fc
    pos = B.ula_positions(N, fc)
    D = float(pos[-1, 1] - pos[0, 1])
    d_r = float(pg.xlmimo.rayleigh_distance(pg.AntennaArray(rows=1, cols=N, fc=fc)))
    th = np.deg2rad(float(angle))
    u = np.array([np.cos(th), np.sin(th), 0.0])
    st, rr = L.polar_codebook(N, fc, rho_min=max(1.0, 2 * D), oversample=int(oversample))   # from twice the aperture
    ff = np.isinf(rr)
    win = 6.0 / N

    def best(a, sin_t, sel=None):
        keep = np.abs(st - sin_t) <= win
        if sel is not None:
            keep &= sel
        A = np.conj(B.spherical_response(pos, fc, B.polar_points(st[keep], rr[keep])))
        return float(np.max(np.abs(A @ a) ** 2)) / N ** 2

    dists = np.geomspace(max(0.5, 0.5 * D), 3 * d_r, 40)
    g_ff, g_dft, g_pol = [], [], []
    w_ff = np.conj(B.spherical_response(pos, fc, 1e9 * u)) / np.sqrt(N)
    for r in dists:
        a = B.spherical_response(pos, fc, r * u)
        g_ff.append(np.abs(w_ff @ a) ** 2 / N)
        g_dft.append(best(a, np.sin(th), ff))
        g_pol.append(best(a, np.sin(th)))
    dist = float(distance)
    xu = dist * u
    w_f = B.focus_beam(pos, fc, xu)
    # depth: focused at the user, gain along the user's direction
    a_line = B.spherical_response(pos, fc, dists[:, None] * u[None])
    depth_f = np.abs(a_line @ w_f) ** 2 / N
    depth_ff = np.abs(a_line @ w_ff) ** 2 / N
    # heat maps around the user
    xs = np.linspace(max(0.3, 0.2 * dist * np.cos(th)), 2.0 * dist * np.cos(th) + 1.0, 90)
    half = max(0.6 * dist, 1.0)
    ys = np.linspace(dist * np.sin(th) - half, dist * np.sin(th) + half, 90)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y, np.zeros_like(X)], axis=-1)
    Agrid = B.spherical_response(pos, fc, P)                     # (ny, nx, N)
    hm_f = 10 * np.log10(np.maximum(np.abs(Agrid @ w_f) ** 2 / N, 1e-4))
    hm_ff = 10 * np.log10(np.maximum(np.abs(Agrid @ w_ff) ** 2 / N, 1e-4))
    a_u = B.spherical_response(pos, fc, xu)
    return {"N": N, "fc": float(nf_fc_ghz), "aperture": round(D, 3), "d_r": round(d_r, 1), "lam_mm": round(lam * 1e3, 3),
            "dists": _f(dists, 3), "far": _f(10 * np.log10(np.maximum(g_ff, 1e-4)), 2),
            "dft": _f(10 * np.log10(np.maximum(g_dft, 1e-4)), 2), "polar": _f(10 * np.log10(np.maximum(g_pol, 1e-4)), 2),
            "depth": {"focus": _f(10 * np.log10(np.maximum(depth_f, 1e-4)), 2), "far": _f(10 * np.log10(np.maximum(depth_ff, 1e-4)), 2)},
            "user": {"d": dist, "angle": float(angle), "x": round(float(xu[0]), 3), "y": round(float(xu[1]), 3),
                     "far_db": round(float(10 * np.log10(max(np.abs(w_ff @ a_u) ** 2 / N, 1e-4))), 2),
                     "dft_db": round(float(10 * np.log10(max(best(a_u, np.sin(th), ff), 1e-4))), 2),
                     "polar_db": round(float(10 * np.log10(max(best(a_u, np.sin(th)), 1e-4))), 2)},
            "codebook": {"size": int(st.size), "far": int(np.sum(ff)), "rho_min": round(max(1.0, 2 * D), 2)},
            "hm": {"x": _f(xs, 3), "y": _f(ys, 3), "focus": [_f(r, 1) for r in hm_f], "far": [_f(r, 1) for r in hm_ff]}}


def beams(what="sweep", fc_ghz=28.0, panel="8x8", ue="1x4", ssb="16", ssb_sub="4x4", channel="CDL-C,100",
          snr_db=-10.0, refine=8, ue_beams=8, drops=12, scs="30", search_channel="TDL-C,300", n_rx=1, cfo=0.3,
          trials=30, shot_snr=-3.0, streams=2, rf=4, bits="2", elements=256, nf_fc_ghz=28.0, distance=10.0,
          angle=20.0, oversample=2, seed=1):
    """Link 1.2 (Link 2.0 module 2): beam management.

    ``what="sweep"``: P1 / P2 / P3 on CDL drops at FR2 against an exhaustive search; ``"search"``:
    cell search (PSS, SSS, PBCH DM-RS, MIB) and its detection rates; ``"hybrid"``: hybrid
    precoding against fully digital; ``"nearfield"``: near-field focusing and the polar codebook.
    """
    t0 = time.time()
    if what == "search":
        out = _bm_search(scs, search_channel, n_rx, float(cfo), trials, shot_snr, int(seed))
    elif what == "hybrid":
        out = _bm_hybrid(float(fc_ghz) * 1e9, panel, ue, channel, streams, rf, bits, float(snr_db), drops, int(seed))
    elif what == "nearfield":
        out = _bm_nearfield(elements, nf_fc_ghz, distance, angle, oversample, int(seed))
    else:
        out = _bm_sweep(float(fc_ghz) * 1e9, panel, ue, ssb, ssb_sub, channel, float(snr_db), refine, ue_beams,
                        drops, int(seed))
    out["what"] = what
    out["ms"] = int(1000 * (time.time() - t0))
    out["version"] = L.__version__
    return out


# --- Link 1.3 (Link 2.0 module 3): link adaptation and HARQ ------------------------------------------
_LA_PORTS = {"2": (1, 1), "4": (1, 2), "8": (2, 2)}       # gNB cross-polarised panel rows x columns
_LA_UE = {"1": None, "2": 1, "4": 2}                       # UE: one V antenna, or cross-polarised pairs
_LA_FC = 3.5e9


def _la_setup(ports, ue, channel):
    rows, cols = _LA_PORTS[str(ports)]
    tx = pg.AntennaArray(rows=rows, cols=cols, polarization="X", element="3gpp")
    u = _LA_UE[str(ue)]
    rx = pg.AntennaArray(rows=1, cols=1, polarization="V") if u is None else pg.AntennaArray(rows=1, cols=u, polarization="X")
    name, ds = str(channel).split(",")
    model = cdl.CDL.from_3gpp(name.split("-")[1], delay_spread=float(ds) * 1e-9)
    csi = L.CSIConfig(codebook="type1", port_order=tuple(int(x) for x in L.port_order(tx)))
    return tx, rx, model, csi


def _la_nan(x):
    return [None if not np.isfinite(v) else round(float(v), 3) for v in np.asarray(x, float)]


def _la_run_summary(r, name):
    return {"name": name, "tput": round(r.throughput_mbps, 2), "se": round(r.spectral_efficiency, 3),
            "bler1": round(r.bler_first, 4), "resid": round(r.residual_bler, 4),
            "retx": round(r.retransmission_share, 4), "idle": round(r.idle_share, 4),
            "mcs": None if not np.isfinite(r.mean_mcs) else round(r.mean_mcs, 2),
            "rank": None if not np.isfinite(r.mean_rank) else round(r.mean_rank, 2), "n_tb": r.n_tb}


def _la_avg(bits, slot_ms, win):
    c = np.cumsum(np.asarray(bits, float))
    k = np.arange(c.size)
    lo = np.maximum(k - win, -1)
    prev = np.where(lo >= 0, c[np.maximum(lo, 0)], 0.0)
    return (c - prev) / ((k - lo) * slot_ms * 1e-3) / 1e6


def adaptation(what="loop", ports="4", ue="2", channel="CDL-C,300", speed_kmh=30.0, snr_db=15.0, period=10,
               slots=80, n_prb=12, olla="both", target=0.1, step_db=0.5, combining="ir", cqi_table="table1",
               mcs_table="qam64", mcs=15, blocks=16, harq_mcs=26, harq_channel="TDLC300-100", harq_snr=10.0,
               harq_blocks=20, seed=1):
    """Link 1.3 (Link 2.0 module 3): CQI, MCS selection, the outer loop and HARQ.

    ``what="loop"``: the closed loop over one CDL channel at ``speed_kmh`` (CSI every ``period``
    slots, used 5 ms after the measurement), with the outer loop (``olla`` "on", "off" or
    "both"), against the MCS perfect CSI of each slot would pick.  ``"report"``: one CSI report
    (RI, PMI, wideband and sub-band CQI) and how it changes with SNR.  ``"curves"``: the AWGN
    reference curves of the MCS and CQI tables and one curve simulated live.  ``"harq"``: chase
    combining against incremental redundancy for MCS ``harq_mcs`` on a TS 38.104 fading channel.
    """
    from propagon.link import adaptation as A
    t0 = time.time()
    seed = int(seed)
    out = {"version": L.__version__, "what": what}
    if what in ("loop", "report"):
        tx, rx, model, csi = _la_setup(ports, ue, channel)
        n_prb = int(min(max(int(n_prb), 4), 52))
        car = L.Carrier(scs_khz=30, n_rb=n_prb)
        P, n_rx = tx.n_ports, rx.n_ports
        sp = float(speed_kmh) / 3.6
        fd = sp * _LA_FC / 299792458.0
        out.update(ports=P, rx=n_rx, n_prb=n_prb, fd=round(fd, 1))
    if what == "loop":
        slots = int(min(max(int(slots), 40), 400))
        period = int(period)
        lead = 4 * 2 + 2
        times = np.arange(lead + slots + 1) * 0.5e-3
        ch = model.channel(_LA_FC, tx_array=tx, rx_array=rx, rng=np.random.default_rng([seed, 21]), speed=sp, times=times)
        harq = A.HARQConfig(combining=str(combining))
        runs, summ = {}, []
        modes = ["on", "off"] if olla == "both" else [olla]
        for m in modes:
            ol = A.OuterLoop(target=float(target), step_db=float(step_db)) if m == "on" else False
            try:
                r = A.run_adaptive(car, ch, float(snr_db), slots, csi=csi, csi_period=period, harq=harq, olla=ol,
                                   cqi_table=cqi_table, genie=m == modes[0], rng=np.random.default_rng([seed, 22]))
            except ValueError as e:
                return {"error": str(e)}
            runs[m] = r
        r0 = runs[modes[0]]
        tr = r0.trace
        sl = r0.slot_ms
        t = np.arange(slots) * sl
        win = 20
        series = {}
        for m, r in runs.items():
            q = r.trace
            new = q["new"].astype(bool)
            nack1 = new & ~q["ack"].astype(bool)
            retx = (q["tx"] > 1)
            series[m] = {"mcs": _la_nan(np.where(new, q["mcs"], np.nan)), "nack": _la_nan(np.where(nack1, q["mcs"], np.nan)),
                         "retx": _la_nan(np.where(retx, q["mcs"], np.nan)), "sinr": _la_nan(q["sinr_db"]),
                         "cqi_db": _la_nan([A.cqi_snr(c, cqi_table) for c in q["cqi"]]),
                         "offset": _la_nan(q["offset_db"]), "layers": [int(v) for v in q["layers"]],
                         "avg": _la_nan(_la_avg(q["delivered"], sl, win)), "ack": [bool(v) for v in q["ack"]],
                         "tx": [int(v) for v in q["tx"]], "cqi": [int(v) for v in q["cqi"]],
                         "summary": _la_run_summary(r, "Outer loop on" if m == "on" else "Outer loop off")}
        g_tbs = tr["genie_tbs"] * (1 - A.cqi_bler_target(cqi_table))
        out.update(t=_f(t, 2), runs=series, modes=modes, genie={"mcs": _la_nan(np.where(tr["genie_mcs"] >= 0, tr["genie_mcs"], np.nan)),
                   "avg": _la_nan(_la_avg(g_tbs, sl, win)), "tput": round(r0.genie_mbps, 2)},
                   reports=[{"t": round(x["usable"] * sl, 2), "cqi": x["cqi"], "ri": x["ri"]} for x in r0.reports],
                   settings=r0.settings, win_ms=win * sl, slots=slots, peak=None, snr=float(snr_db),
                   cqi_thr=_la_nan(A.cqi_thresholds(cqi_table)[1:]), mcs_table=r0.settings["mcs_table"])
    elif what == "report":
        ch = model.channel(_LA_FC, tx_array=tx, rx_array=rx, rng=np.random.default_rng([seed, 21]))
        perm = list(csi.port_order)
        H = A._prb_channel(ch, car, 0.0, np.arange(n_prb))[:, :, perm]
        H = H / np.sqrt(np.mean(np.abs(H) ** 2))
        n0 = 10 ** (-float(snr_db) / 10)
        sb = 4 if n_prb >= 24 else None
        try:
            fb = A.csi_feedback(H, n0, csi, cqi_table, subband_size=sb)
        except ValueError as e:
            return {"error": str(e)}
        sweep = np.arange(-10.0, 35.1, 2.5)
        rk, cq, eff = [], [], []
        for s in sweep:
            f = A.csi_feedback(H, 10 ** (-s / 10), csi, cqi_table)
            rk.append(f.rank)
            cq.append(f.cqi)
            eff.append(f.efficiency)
        rows = A.cqi_table(cqi_table)
        thr = A.cqi_thresholds(cqi_table)
        out.update(rank=fb.rank, cqi=fb.cqi, eff_sinr=round(fb.effective_sinr_db, 2), sinr=[_f(fb.sinr_db[:, j], 2) for j in range(fb.rank)],
                   rates={str(k): round(v, 4) for k, v in fb.rates.items()}, pmi_bits=int(fb.pmi.bits),
                   i1={k: (int(v) if np.ndim(v) == 0 else [int(x) for x in np.ravel(v)]) for k, v in fb.pmi.i1.items()},
                   i2=[int(x) for x in np.ravel(fb.pmi.i2)][:16], subband=sb,
                   sb_cqi=[int(c) for c in fb.subband_cqi], sb_codes=[int(c) for c in fb.subband_codes],
                   sb_first=[int(u[0]) for u in fb.subbands], sb_last=[int(u[-1]) for u in fb.subbands],
                   thr=round(float(thr[fb.cqi]), 2) if fb.cqi else None,
                   thr_next=round(float(thr[fb.cqi + 1]), 2) if 0 < fb.cqi < 15 else None,
                   qm=rows[fb.cqi][1], rate=None if rows[fb.cqi][2] is None else round(float(rows[fb.cqi][2] * 1024), 1),
                   sweep={"snr": _f(sweep, 1), "rank": rk, "cqi": cq, "eff": _f(eff, 3)}, snr=float(snr_db))
    elif what == "curves":
        data = A.awgn_reference()
        ent = data["entries"]
        rows = L.sch.mcs_table(mcs_table)
        mt = A.mcs_thresholds(mcs_table)
        pts = [{"i": i, "qm": q, "rate": round(r * 1024, 1), "eff": round(e, 4), "thr": round(float(mt[i]), 2)} for i, q, r, e in rows]
        cq = {t: _la_nan(A.cqi_thresholds(t)[1:]) for t in ("table1", "table2", "table3", "table4")}
        cq_eff = {t: [float(x[3]) for x in A.cqi_table(t)[1:]] for t in ("table1", "table2", "table3", "table4")}
        grid = np.arange(-15.0, 35.01, 0.5)
        qms = sorted({p["qm"] for p in pts} | {x[1] for t in cq_eff for x in A.cqi_table(t)[1:] if t == cqi_table})
        bicm = {str(q): _f(q * A._mi_curve(q, grid)[0], 3) for q in qms}
        gaps = {}
        for q in (2, 4, 6, 8, 10):
            e = sorted((x for x in ent if x["qm"] == q), key=lambda x: x["rate1024"])
            gaps[str(q)] = {"rate": [x["rate1024"] for x in e], "gap": [round(x["threshold_db"] - x["mi_db"], 3) for x in e]}
        i = int(min(max(int(mcs), 0), max(p["i"] for p in pts)))
        if i not in mt:
            i = max(k for k in mt if k <= i)
        qm, R = L.mcs(i, mcs_table)
        thr = mt[i]
        snr = np.round(np.round(thr, 1) + np.arange(-0.2, 0.21, 0.1), 2)
        n_tb = int(min(max(int(blocks), 8), 400))
        live = A.awgn_bler(qm, R, snr, n_tb=n_tb, target_errors=max(10, n_tb // 2), rng=np.random.default_rng([seed, 23]))
        ship = next(x for x in ent if x["qm"] == qm and abs(x["rate1024"] - float(R * 1024)) < 1e-6)
        na = A.bler_normal(qm, R, snr - (thr - A.normal_threshold(qm, R)))
        out.update(mcs_table=mcs_table, points=pts, cqi=cq, cqi_eff=cq_eff, grid=_f(grid, 2), bicm=bicm,
                   shannon=_f(np.log2(1 + 10 ** (grid / 10)), 3), gaps=gaps, sel=i, qm=qm, rate=round(float(R * 1024), 1),
                   thr=round(float(thr), 2), normal=round(float(A.normal_threshold(qm, R)), 2),
                   normal5=round(float(A.normal_threshold(qm, R, 1e-5)), 2),
                   live={"snr": _f(snr, 2), "bler": _f(live["bler"], 4), "blocks": live["blocks"], "tbs": live["tbs"], "C": live["C"]},
                   ship={"snr": _f(ship["snr_db"], 2), "bler": _f(ship["bler"], 4)}, normal_curve=_sig(na, 3),
                   ref=data["reference_resource"], receiver=data["receiver"])
    elif what == "harq":
        from propagon.link import conformance as V
        i = int(harq_mcs)
        mcs_table = "qam64"                       # the HARQ mode always uses the 64QAM table
        try:
            qm, R = L.mcs(i, mcs_table)
        except (ValueError, IndexError) as e:
            return {"error": str(e)}
        car = L.Carrier(scs_khz=30, n_rb=12)
        pd = L.SharedChannel(link="downlink", start_symbol=2, n_symbols=12)
        n_tb = int(min(max(int(harq_blocks), 8), 200))
        s0 = float(harq_snr)
        snr = np.round(s0 + np.arange(-3.0, 3.01, 3.0), 1)
        res = {}
        for name, rvs in (("chase", (0, 0, 0, 0)), ("ir", (0, 2, 3, 1))):
            h = V.run_harq(car, pd, qm, float(R), snr, channel=str(harq_channel), n_rx=2, n_tb=n_tb, rv_sequence=rvs,
                           estimator="perfect", rng=np.random.default_rng([seed, 24]))
            res[name] = {"after": [_f(b, 4) for b in h.bler_after], "tput": _f(h.throughput, 4),
                         "resid": _f(h.residual_bler, 4), "tx": _f(h.transmissions, 3)}
            tbs, G = h.tbs, h.G
        mid = int(np.argmin(np.abs(snr - s0)))
        out.update(snr=_f(snr, 1), res=res, mid=mid, qm=qm, rate=round(float(R * 1024), 1), mcs=i, mcs_table=mcs_table,
                   tbs=tbs, G=G, n_tb=n_tb, channel=str(harq_channel), rvs={"chase": [0, 0, 0, 0], "ir": list(A.rv_sequence(0))})
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --------------------------------------------------------------------------- Link 1.4: impairments
_HW_SCS = (15, 30, 60, 120, 240, 480, 960)


def _hw_pn(name, fc, side):
    if name in (None, "", "none"):
        return None
    if name.startswith("wiener"):
        return L.PhaseNoise.wiener(float(name.split(":")[1]))
    return L.PhaseNoise.from_3gpp(name, fc, side)


def _hw_carrier(scs, n_rb, nfft=None):
    scs = float(scs)
    if scs >= 480:
        n_rb = min(int(n_rb), 32)
    return L.Carrier(n_rb=int(n_rb), scs_khz=scs, nfft=nfft)


def _hw_slots(car, ch, n_slots, scheme, rng):
    q = L.bits_per_symbol(scheme)
    sg = L.slot_grid(car, ch)
    grids = [L.slot_grid(car, ch, slot=s).map(L.modulate(rng.integers(0, 2, sg.n_data_re * q), scheme)[None])[0]
             for s in range(n_slots)]
    return sg, np.concatenate(grids, axis=1)


def _hw_pick(z, n, rng):
    z = np.asarray(z).ravel()
    if z.size > n:
        z = z[rng.choice(z.size, n, replace=False)]
    return {"re": _f(z.real, 3), "im": _f(z.imag, 3)}


def _hw_band(fc):
    return "FR2" if fc > 7.125e9 else "FR1"


def impairments(what="pn", pn_tx="38.803-ex2", pn_rx="38.803-ex2", fc_ghz=28.0, scs_khz=120, scheme="64QAM",
                pa_model="28GHz-CMOS", memory=False, dpd="both", backoff_db=10.0, band="fr2", rapp_p=2.0,
                iq_amp_db=0.5, iq_phase_deg=3.0, lo_dbc=-30.0, adc_bits=6, ppm=0.1, rf_fc_ghz=3.5,
                link_fc_ghz=28.0, link_pn="38.803-ex2", link_pa="28GHz-CMOS", link_ibo=12.0, link_dpd=True,
                link_iq=True, link_adc=8, link_ppm=0.1, ptrs_l=1, ptrs_k=2, mcs=27, n_rb=24, blocks=8,
                snr_lo=18.0, snr_hi=30.0, seed=1):
    """Link 1.4 (Link 2.0 module 4): hardware impairments.

    ``what="pn"``: phase noise models (TX = BS side, RX = UE side) at ``fc_ghz``, their CPE and
    ICI against the subcarrier spacing, and one slot simulated at ``scs_khz``.  ``"pa"``: a PA
    model at ``backoff_db`` (with or without memory and DPD), its AM/AM and AM/PM, spectrum, EVM
    (TS 38.104 Annex B / C) and ACLR against the back-off.  ``"rf"``: IQ imbalance, LO leakage,
    ADC bits and frequency error on a 20 MHz carrier.  ``"link"``: a coded link through the whole
    chain, without tracking, with the PT-RS and with CFO correction and the PT-RS.
    """
    from propagon.link import impairments as I
    t0 = time.time()
    seed = int(seed)
    rng = np.random.default_rng([seed, 41])
    out = {"version": L.__version__, "what": what}
    try:
        if what == "pn":
            out.update(_hw_phase_noise(I, pn_tx, pn_rx, float(fc_ghz) * 1e9, float(scs_khz), scheme, rng))
        elif what == "pa":
            out.update(_hw_pa(I, pa_model, bool(memory), str(dpd), float(backoff_db), str(band), scheme,
                              float(rapp_p), rng))
        elif what == "rf":
            out.update(_hw_rf(I, float(iq_amp_db), float(iq_phase_deg), float(lo_dbc), int(adc_bits), float(ppm),
                              float(rf_fc_ghz) * 1e9, rng))
        elif what == "link":
            out.update(_hw_link(I, float(link_fc_ghz) * 1e9, link_pn, link_pa, float(link_ibo), bool(link_dpd),
                                bool(link_iq), int(link_adc), float(link_ppm), int(ptrs_l), int(ptrs_k), int(mcs),
                                int(n_rb), int(blocks), float(snr_lo), float(snr_hi), seed))
        else:
            return {"error": f"unknown mode {what!r}"}
    except ValueError as e:
        return {"error": str(e)}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


def _hw_phase_noise(I, pn_tx, pn_rx, fc, scs, scheme, rng):
    tx, rx = _hw_pn(pn_tx, fc, "bs"), _hw_pn(pn_rx, fc, "ue")
    pns = [p for p in (tx, rx) if p is not None]
    f = np.geomspace(1e3, 1e9, 121)
    psd = {k: (_f(p.psd_db(f), 2) if p is not None else None) for k, p in (("tx", tx), ("rx", rx))}
    names = {"tx": tx.name if tx else "none", "rx": rx.name if rx else "none"}
    if not pns:
        raise ValueError("choose a phase noise model for the transmitter or the receiver")
    tot = sum(p.psd(f) for p in pns)
    sweep = {"scs": list(_HW_SCS), "no": [], "cpe": [], "ici": [], "cpe_deg": []}
    for s in _HW_SCS:
        r = I.phase_noise_evm(pns, s * 1e3)
        sweep["no"].append(round(r["evm_no_tracking"], 3))
        sweep["cpe"].append(round(r["evm_cpe_corrected"], 3))
        sweep["ici"].append(round(float(10 * np.log10(r["ici"])), 2))
        sweep["cpe_deg"].append(round(float(np.degrees(np.sqrt(r["cpe"]))), 3))
    car = _hw_carrier(scs, 24)
    th = I.phase_noise_evm(pns, scs * 1e3, car.sample_rate)
    ch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0))
    n_slots = 24
    sg, ideal = _hw_slots(car, ch, n_slots, scheme, rng)
    x = L.ofdm_modulate(ideal, car)
    n = x.size
    phi = np.zeros(n)
    for p in pns:
        phi = phi + p.generate(n, car.sample_rate, rng=rng)
    Y = L.ofdm_demodulate(x * np.exp(1j * phi), car, n_slots)
    S = car.symbols_per_slot
    d = sg.data
    e_no, e_cpe, z_no, z_cpe, cpe_sym = [], [], [], [], []
    for s in range(n_slots):
        Ys, Is = Y[:, s * S:(s + 1) * S], ideal[:, s * S:(s + 1) * S]
        ref = np.angle(np.vdot(Is[:, 2], Ys[:, 2]))                      # the DM-RS symbol's phase
        Zn = Ys * np.exp(-1j * ref)
        cp = np.angle(np.sum(np.conj(Is) * Ys, axis=0))
        Zc = Ys * np.exp(-1j * cp)[None]
        e_no.append(np.sum(np.abs(Zn[d] - Is[d]) ** 2) / np.sum(np.abs(Is[d]) ** 2))
        e_cpe.append(np.sum(np.abs(Zc[d] - Is[d]) ** 2) / np.sum(np.abs(Is[d]) ** 2))
        z_no.append(Zn[d])
        z_cpe.append(Zc[d])
        if s == 0:
            cpe_sym = cp - ref
    spl = car.slot_samples(1)
    stride = max(1, spl // 600)
    t_us = np.arange(0, spl, stride) / car.sample_rate * 1e6
    ph0 = phi[:spl:stride] - phi[car.symbol_starts(1)[2] + car.cp_lengths(1)[2]: car.symbol_starts(1)[3]].mean()
    starts = car.symbol_starts(1)
    mids = (starts + car.cp_lengths(1) + car.nfft / 2) / car.sample_rate * 1e6
    return {"f": _sig(f, 4), "psd": psd, "psd_total": _f(10 * np.log10(tot), 2), "names": names, "sweep": sweep,
            "scs": scs, "fc_ghz": fc / 1e9, "n_rb": car.n_rb, "nfft": car.nfft, "fs_mhz": round(car.sample_rate / 1e6, 2),
            "theory": {"no": round(th["evm_no_tracking"], 3), "cpe": round(th["evm_cpe_corrected"], 3),
                       "ici_db": round(float(10 * np.log10(th["ici"])), 2), "cpe_deg": round(float(np.degrees(np.sqrt(th["cpe"]))), 3)},
            "sim": {"no": round(100 * float(np.sqrt(np.mean(e_no))), 3), "cpe": round(100 * float(np.sqrt(np.mean(e_cpe))), 3)},
            "rms_deg": round(float(np.degrees(np.sqrt(sum(p.variance(1e3, car.sample_rate / 2) for p in pns)))), 3),
            "trace": {"t": _f(t_us, 3), "phase": _f(np.degrees(ph0), 3), "sym_t": _f(mids, 3),
                      "sym_cpe": _f(np.degrees(cpe_sym), 3)},
            "const": {"no": _hw_pick(np.concatenate(z_no), 1500, rng), "cpe": _hw_pick(np.concatenate(z_cpe), 1500, rng)},
            "scheme": scheme, "slots": n_slots}


def _hw_pa(I, model, memory, dpd, ibo, band, scheme, rapp_p, rng):
    fr2 = band == "fr2"
    fc = 28e9 if fr2 else 2.1e9
    car = L.Carrier(n_rb=66, scs_khz=120, nfft=4096) if fr2 else L.Carrier(n_rb=51, scs_khz=30, nfft=4096)
    params = {"p": rapp_p} if model == "rapp" else None
    if model == "rapp" and memory:
        memory = False
    sg, ideal = _hw_slots(car, L.SharedChannel(), 1, scheme, rng)
    cp, w = int(car.cp_lengths(1)[1]), I.evm_window(car)["w"]
    x = L.ofdm_modulate(ideal, car, window=(cp - w) // 2)
    modes = {"off": [False], "on": [True], "both": [False, True]}[dpd]

    def amp(b, d):
        return I.PowerAmplifier(model, memory=memory, backoff_db=b, dpd=d, params=params)

    lim_aclr = I.aclr(x, car, fc=fc)["limit_db"]
    lim_evm = I.evm_limit(scheme, fc=fc)
    res, spec, const = {}, {}, {}
    f, P0 = I.spectrum(x, car.sample_rate, nfft=2048)
    norm = P0.max()
    sel = np.arange(0, f.size, 4)
    spec["ideal"] = _f(10 * np.log10(P0[sel] / norm + 1e-30), 2)
    for d in modes:
        key = "dpd" if d else "pa"
        y = amp(ibo, d)(x, car.sample_rate)
        m = L.measure_evm(y, car, sg, ideal)
        a = I.aclr(y, car, fc=fc)
        res[key] = {"evm": round(m.evm, 3), "aclr": round(a["worst_db"], 2), "aclr_all": {k: round(v, 2) for k, v in a["aclr_db"].items()}}
        _, P = I.spectrum(y, car.sample_rate, nfft=2048)
        spec[key] = _f(10 * np.log10(P[sel] / norm + 1e-30), 2)
        const[key] = _hw_pick(m.symbols, 1500, rng)
    sweep = {"ibo": [4, 6, 8, 10, 12, 14]}
    for d in modes:
        key = "dpd" if d else "pa"
        ev, ac = [], []
        for b in sweep["ibo"]:
            y = amp(b, d)(x, car.sample_rate)
            ev.append(round(L.measure_evm(y, car, sg, ideal).evm, 3))
            ac.append(round(I.aclr(y, car, fc=fc)["worst_db"], 2))
        sweep[key] = {"evm": ev, "aclr": ac}
    pa = amp(ibo, False)
    r, out_amp, ph = pa.am_am_pm(np.linspace(0, 1.2 if model != "rapp" else 2.0, 121))
    papr = np.abs(x) / np.sqrt(np.mean(np.abs(x) ** 2))
    rms_in = 10 ** (-ibo / 20) * (1.0 if model != "rapp" else 1.0)
    return {"model": model, "label": pa.label, "memory": memory, "ibo": ibo, "band": band, "fc_ghz": fc / 1e9,
            "n_rb": car.n_rb, "scs": car.scs_khz, "bw_mhz": I.channel_bandwidth(car), "fs_mhz": round(car.sample_rate / 1e6, 2),
            "am": {"r": _f(r, 3), "out": _f(out_amp, 4), "phase": _f(ph, 3)}, "rms_in": round(rms_in, 4),
            "peak_in": round(float(rms_in * np.quantile(papr, 0.9999)), 4),
            "saturation": round(float(pa._input_limit() or 1.0), 3),
            "f_mhz": _f(f[sel] / 1e6, 3), "spec": spec, "res": res, "sweep": sweep, "const": const,
            "limits": {"aclr": lim_aclr, "evm": lim_evm}, "scheme": scheme,
            "papr_db": round(float(20 * np.log10(np.quantile(papr, 0.9999))), 2), "w": I.evm_window(car)}


def _hw_rf(I, amp_db, ph_deg, lo_dbc, bits, ppm, fc, rng):
    car = L.Carrier(n_rb=51, scs_khz=30, nfft=1024)
    fs = car.sample_rate
    # a half-band slot (upper RBs only) shows the image on the other half
    half = L.SharedChannel(rb_start=26, n_rb=25)
    sgh, gh = _hw_slots(car, half, 1, "64QAM", rng)
    xh = L.ofdm_modulate(gh, car)
    yh = I.lo_leakage(I.iq_imbalance(xh, amp_db, ph_deg), lo_dbc)
    zh = I.iq_compensate(yh)[0]
    f, P0 = I.spectrum(xh, fs, nfft=1024)
    _, P1 = I.spectrum(yh, fs, nfft=1024)
    _, P2 = I.spectrum(zh, fs, nfft=1024)
    ref = np.median(P0[P0 > P0.max() * 0.1])
    spec = {"ideal": _f(10 * np.log10(P0 / ref + 1e-30), 2), "imp": _f(10 * np.log10(P1 / ref + 1e-30), 2),
            "comp": _f(10 * np.log10(P2 / ref + 1e-30), 2)}
    # two full slots: what each impairment does to 64QAM (the receiver's reference: each slot's
    # DM-RS symbol, as a channel estimate without further tracking would give)
    ch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0))
    sg, g = _hw_slots(car, ch, 2, "64QAM", rng)
    x = L.ofdm_modulate(g, car)
    S = car.symbols_per_slot
    l0 = sg.dmrs_symbols[0]
    hz = ppm * 1e-6 * fc

    def evm_of(y, cfo=False):
        if cfo:
            y = I.correct_cfo(y, car, 2)[0]
        Y = L.ofdm_demodulate(y, car, 2)
        z, e2, den = [], 0.0, 0.0
        for s in range(2):
            Ys, Gs = Y[:, s * S:(s + 1) * S], g[:, s * S:(s + 1) * S]
            gb = np.vdot(Gs[:, l0], Ys[:, l0]) / np.vdot(Gs[:, l0], Gs[:, l0])
            Zs = Ys[sg.data] / gb
            e2 += float(np.sum(np.abs(Zs - Gs[sg.data]) ** 2))
            den += float(np.sum(np.abs(Gs[sg.data]) ** 2))
            z.append(Zs)
        return 100 * float(np.sqrt(e2 / den)), np.concatenate(z)

    y_iq = I.iq_imbalance(x, amp_db, ph_deg)
    e_iq, z_iq = evm_of(y_iq)
    e_iqc, z_iqc = evm_of(I.iq_compensate(y_iq)[0])
    e_lo, z_lo = evm_of(I.lo_leakage(x, lo_dbc))
    y_f = I.frequency_offset(x, hz, fs)
    e_f, z_f = evm_of(y_f)
    e_fc, z_fc = evm_of(y_f, cfo=True)
    bits_axis = list(range(1, 11))
    sndr = [round(I.quantizer_sndr(b)["sndr_db"], 2) for b in bits_axis]
    adc_sim = []
    for b in bits_axis:
        e, _ = evm_of(I.quantize(x, b))
        adc_sim.append(round(float(-20 * np.log10(e / 100)), 2))
    e_adc, z_adc = evm_of(I.quantize(x, bits))
    ppm_axis = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    ev_raw, ev_cfo = [], []
    for p in ppm_axis:
        yy = I.frequency_offset(x, p * 1e-6 * fc, fs)
        ev_raw.append(round(evm_of(yy)[0], 3))
        ev_cfo.append(round(evm_of(yy, cfo=True)[0], 3))
    req = I.requirements()["ts38101_1"]
    irr = I.image_rejection_db(amp_db, ph_deg)
    return {"f_mhz": _f(f / 1e6, 3), "spec": spec, "irr": round(irr, 2) if np.isfinite(irr) else None,
            "image_limit": [v["db"] for v in req["iq_image"]], "leak_limit": [v["dbc"] for v in req["carrier_leakage"]],
            "evm": {"iq": round(e_iq, 3), "iq_comp": round(e_iqc, 3), "lo": round(e_lo, 3), "cfo": round(e_f, 3),
                    "cfo_corr": round(e_fc, 3), "adc": round(e_adc, 3)},
            "const": {"iq": _hw_pick(z_iq, 1200, rng), "iq_comp": _hw_pick(z_iqc, 1200, rng), "lo": _hw_pick(z_lo, 1200, rng),
                      "cfo": _hw_pick(z_f, 1200, rng), "adc": _hw_pick(z_adc, 1200, rng)},
            "adc": {"bits": bits_axis, "theory": sndr, "sim": adc_sim, "inband_db": round(float(10 * np.log10(car.nfft / car.n_sc)), 2)},
            "ppm": {"ppm": ppm_axis, "raw": ev_raw, "cfo": ev_cfo, "fc_ghz": fc / 1e9, "scs": car.scs_khz},
            "hz": round(hz, 1), "scs": car.scs_khz, "fc_ghz": fc / 1e9, "lo_dbc": lo_dbc, "bits": bits, "ppm_sel": ppm,
            "freq_limits": {"bs_wa": I.requirements()["ts38104"]["frequency_error_ppm"]["wide_area"],
                            "ue": req["frequency_error_ppm"]}}


def _hw_budget(car, pd, fc, pn, pa, iq, adc, rng):
    """EVM of each impairment alone and of all together (8 slots, no noise), as TS 38.104 Annex B
    measures it: per slot the frequency offset and common phase removed, not each symbol's."""
    from propagon.link import impairments as I
    from propagon.link.numerology import bandwidth_table
    try:
        I.channel_bandwidth(car)
    except ValueError:          # not a TS 38.104 bandwidth: the EVM window of the next larger one
        tab = sorted(bandwidth_table("FR2-1" if car.scs_khz >= 120 else "FR1")[float(car.scs_khz)].items())
        bw = next((b for b, n in tab if n >= car.n_rb), tab[-1][0])
        car = L.Carrier(n_rb=car.n_rb, scs_khz=car.scs_khz, nfft=car.nfft, bandwidth_mhz=bw)
    sg, ideal = _hw_slots(car, pd, 8, "64QAM", rng)
    x = L.ofdm_modulate(ideal, car)
    fs = car.sample_rate
    parts = []
    if pn != "none":
        parts += [("Phase noise, gNB", {"tx_phase_noise": pn}), ("Phase noise, UE", {"rx_phase_noise": pn})]
    if pa is not None:
        parts.append(("Power amplifier", {"pa": pa}))
    if iq:
        parts.append(("IQ imbalance, compensated", {"rx_iq": (0.5, 3.0), "iq_compensation": True}))
    if adc:
        parts.append((f"ADC, {adc} bits", {"adc_bits": adc}))
    allkw = {k: v for _, d in parts for k, v in d.items()}
    if len(parts) > 1:
        parts.append(("All together", allkw))
    out = []
    for j, (name, kw) in enumerate(parts):
        imp = L.Impairments(fc=fc, **kw)
        y = imp.receive(imp.transmit(x, fs, rng=[j, 1]), fs, rng=[j, 2])
        out.append({"name": name, "evm": round(L.measure_evm(y, car, sg, ideal).evm, 3)})
    return out


def _hw_link(I, fc, pn, pa_model, ibo, dpd, iq, adc, ppm, ptrs_l, ptrs_k, mcs, n_rb, blocks, lo, hi, seed):
    scs = 120.0 if fc > 7.125e9 else 30.0
    n_rb = int(min(max(n_rb, 8), 66))
    car = L.Carrier(n_rb=n_rb, scs_khz=scs)
    pd = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0),
                         ptrs=L.PTRSConfig(time_density=ptrs_l, frequency_density=ptrs_k))
    pa = None if pa_model == "none" else I.PowerAmplifier(pa_model, backoff_db=ibo, dpd=dpd)
    imp = L.Impairments(fc=fc, tx_phase_noise=None if pn == "none" else pn, rx_phase_noise=None if pn == "none" else pn,
                        pa=pa, rx_iq=(0.5, 3.0) if iq else None, iq_compensation=iq, adc_bits=adc or None,
                        frequency_error_ppm=ppm)
    lo, hi = min(lo, hi), max(lo, hi)
    snr = np.round(np.linspace(lo, hi, 5), 1)
    nb = int(min(max(blocks, 4), 100))
    qm, R = L.mcs(mcs, "qam64")
    kw = {"mcs_index": mcs, "table": "qam64", "snr_db": snr, "n_blocks": nb, "pdsch": pd, "estimator": "ls",
          "target_errors": max(2, nb // 2), "rng": np.random.default_rng([seed, 42])}
    curves = {"ideal": L.run_coded(car, **kw)}
    for name, tr in (("none", "none"), ("ptrs", "ptrs"), ("both", "cfo+ptrs")):
        curves[name] = L.run_coded(car, impairments=imp, phase_tracking=tr, **kw)
    sg = L.slot_grid(car, pd)
    budget = _hw_budget(car, pd, fc, pn, pa, iq, adc, np.random.default_rng([seed, 43]))
    return {"snr": _f(snr, 1), "bler": {k: _f(v.bler, 4) for k, v in curves.items()}, "budget": budget,
            "tput": {k: _f(v.throughput_mbps, 3) for k, v in curves.items()},
            "raw": {k: _sig(v.raw_ber, 3) for k, v in curves.items()}, "tbs": curves["ideal"].tbs, "qm": qm,
            "rate": round(float(R * 1024), 1), "mcs": mcs, "n_rb": n_rb, "scs": scs, "fc_ghz": fc / 1e9, "blocks": nb,
            "ptrs_re": int(sg.ptrs_re.sum()), "ptrs_symbols": len(sg.ptrs_symbols), "pa": pa.label if pa else "none",
            "pn": pn, "ppm": ppm, "hz": round(ppm * 1e-6 * fc, 1), "adc": adc, "iq": iq, "ibo": ibo, "dpd": dpd,
            "peak_mbps": round(curves["ideal"].tbs / (1e-3 * 15 / scs) / 1e6, 3)}


# --------------------------------------------------------------------------- Link 2.0 module 5: abstraction
_AB_DATA = (3, 4, 5, 6, 8, 9, 10, 12, 13)     # PDSCH symbols of the CSI reference resource without DM-RS
_AB_NSC = 624                                  # 52 PRBs
_AB_SCS = 30e3
_AB_MODELS = {}


def _ab_model(esm="miesm", beta="calibrated"):
    from propagon.link import abstraction as AB
    key = (esm, beta)
    if key not in _AB_MODELS:
        _AB_MODELS[key] = AB.L2SModel(esm, beta)
    return _AB_MODELS[key]


def _ab_rate(table, mcs):
    qm, R = L.mcs(int(mcs), table)
    return int(qm), R


def _ab_gains(channel, speed_kmh, n_rx, rng):
    """Post-MRC SNR gain (9 data symbols, 624 subcarriers) of one TDL drop, mean 1."""
    name, ds = str(channel).split(",")
    tdl = cdl.TDL.from_3gpp(name.split("-")[1], delay_spread=float(ds) * 1e-9)
    t = np.array(_AB_DATA) / (14 * 2000.0)
    ch = tdl.channel(fc=3.5e9, speed=float(speed_kmh) / 3.6, times=t, n_rx=int(n_rx), rng=rng)
    f = (np.arange(_AB_NSC) - _AB_NSC // 2) * _AB_SCS
    tau = np.asarray(ch.delays)[0]
    H = np.einsum("fp,trp->trf", np.exp(-2j * np.pi * f[:, None] * tau[None]), np.asarray(ch.coeff)[:, :, 0, :])
    g = np.sum(np.abs(H) ** 2, axis=1)
    return g / g.mean(), f


def _ab_decode(sinr_lin, qm, R, n, rng):
    """Decode ``n`` transport blocks over per-RE SINRs (one AWGN channel per RE, the receiver
    knows each RE's SINR): (TB failed, code blocks failed)."""
    from propagon.link.adaptation import SCHEME
    from propagon.link.modulation import demodulate, modulate, random_bits
    from propagon.link.sch import sch_decode, sch_encode
    tbs = L.transport_block_size(qm, R, n_re=sinr_lin.size)
    G = sinr_lin.size * qm
    bits = np.stack([random_bits(tbs, rng) for _ in range(n)])
    x = modulate(sch_encode(bits, R, G, qm).reshape(-1), SCHEME[qm]).reshape(n, -1)
    z = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
    y = x + z / np.sqrt(sinr_lin)[None]
    nv = np.broadcast_to(1 / sinr_lin, x.shape).reshape(-1)
    llr = demodulate(y.reshape(-1), SCHEME[qm], nv, method="maxlog").reshape(n, -1)
    res = sch_decode(llr, tbs, R, qm, 1)
    ok = res.tb_ok & np.all(res.bits == bits, axis=1)
    return ~ok, ~res.cb_ok


def abstraction(what="esm", channel="TDL-C,300", speed_kmh=3.0, n_rx=1, offset_db=0.0, table="qam64", mcs=12,
                blocks=20, first_db=-1.0, seed=1):
    """Link 2.0 module 5: the link-to-system abstraction.

    ``what="esm"``: one TDL drop (52 PRBs at 30 kHz, the 9 data symbols of the CSI reference
    resource) at the mean SINR that puts its calibrated MIESM effective SINR ``offset_db``
    above the MCS's 10 % point: each mapping's effective SINR and block error rate, the
    effective SINR of each code block, and ``blocks`` transport blocks decoded live on the drop.
    ``"awgn"``: the AWGN model of MCS ``mcs`` on allocations from 2 to 273 PRBs against the
    decoder.  ``"fading"``: the fading calibration (beta, bias and spread of each mapping).
    ``"harq"``: block errors after each transmission, chase combining against incremental
    redundancy, and the checks against the decoder.
    """
    from propagon.link import abstraction as AB
    from propagon.link import adaptation as A
    t0 = time.time()
    seed = int(seed)
    data = AB.l2s_data()
    try:
        qm, R = _ab_rate(table, mcs)
    except (ValueError, KeyError, IndexError):
        return {"error": f"MCS {mcs} is not in the {table} table"}
    r1024 = round(float(R * 1024), 1)
    mi = _ab_model()
    out = {"version": L.__version__, "what": what, "qm": qm, "rate": r1024, "mcs": int(mcs), "table": table}
    if what == "esm":
        rng = np.random.default_rng([seed, 51])
        g, f = _ab_gains(channel, speed_kmh, n_rx, rng)
        gdb = 10 * np.log10(np.maximum(g, 1e-12)).reshape(-1)
        thr = mi.threshold(qm, R)
        lo, hi = thr - 30.0, thr + 60.0                       # mean SINR that puts the MIESM at thr + offset
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mi.effective_sinr(mid + gdb, qm, R) < thr + float(offset_db) else (lo, mid)
        snr_db = round(0.5 * (lo + hi), 2)
        sinr = snr_db + gdb.reshape(g.shape)                                          # (9, 624) dB
        s = sinr.reshape(-1)
        maps = [("MIESM", _ab_model()), ("MIESM, beta 1", _ab_model("miesm", 1.0)), ("EESM", _ab_model("eesm")),
                ("Capacity", _ab_model("capacity")), ("Linear average", _ab_model("linear"))]
        rows, sweep = [], {}
        shifts = np.arange(-4.0, 4.01, 0.25)
        for name, m in maps:
            blk = m.transmit(s, qm, R)
            rows.append({"name": name, "esm": round(m.effective_sinr(s, qm, R), 3), "beta": round(m.beta(qm, R), 3),
                         "bler": round(blk.bler, 4)})
            sweep[name] = _f([m.transmit(s + d, qm, R).bler for d in shifts], 4)
        blk = mi.transmit(s, qm, R)
        grid = np.round(np.arange(thr - 3.0, thr + 2.01, 0.1), 2)
        live = None
        nb = int(min(max(int(blocks), 0), 60))
        if nb:
            tb_err, cb_err = _ab_decode(10 ** (s / 10), qm, R, nb, np.random.default_rng([seed, 52]))
            live = {"n": nb, "bler": round(float(tb_err.mean()), 4), "errors": int(tb_err.sum()),
                    "cb": _f(cb_err.mean(axis=0), 4)}
        out.update(f=_f(f / 1e6, 3), sinr=[_f(x, 2) for x in sinr], rows=rows, thr=round(thr, 3), grid=_f(grid, 2),
                   awgn=_sig(mi.bler(grid, qm, R), 4), shifts=_f(float(snr_db) + shifts, 2), sweep=sweep,
                   cb_sinr=_f(blk.cb_sinr_db, 3), cb_bler=_sig(blk.cb_bler, 4), C=int(blk.layout.C),
                   tbs=int(blk.tbs), live=live, snr=float(snr_db), offset=float(offset_db), channel=channel, rx=int(n_rx),
                   speed=float(speed_kmh))
    elif what == "awgn":
        ent = next((e for e in A.awgn_reference()["entries"] if e["qm"] == qm and abs(e["rate1024"] - r1024) < 0.01), None)
        fit = next((e for e in data["awgn"] if e["qm"] == qm and abs(e["rate1024"] - r1024) < 0.01), None)
        sizes = [2, 6, 24, 52, 106, 273]
        thr52 = mi.threshold(qm, R)
        grid = np.round(np.arange(thr52 - 3.5, thr52 + 2.01, 0.05), 2)
        curves = {n: _sig(mi.bler(grid, qm, R, n_re=108 * n), 4) for n in sizes}
        prbs = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 52, 64, 106, 160, 216, 273]
        line = [round(mi.threshold(qm, R, n_re=108 * n), 3) for n in prbs]
        checks = [e for e in data["sizes"]["entries"] if e["qm"] == qm and abs(e["rate1024"] - r1024) < 0.01]
        params = {}
        for e in data["awgn"]:
            params.setdefault(str(e["qm"]), {"rate": [], "delta": [], "kappa": []})
            params[str(e["qm"])]["rate"].append(e["rate1024"])
            params[str(e["qm"])]["delta"].append(e["delta_db"])
            params[str(e["qm"])]["kappa"].append(e["kappa"])
        d, k = mi.decoder_params(qm, R)
        out.update(grid=_f(grid, 2), curves={str(n): c for n, c in curves.items()}, sizes=sizes, prbs=prbs, line=line,
                   ship=None if ent is None else {"snr": _f(ent["snr_db"], 2), "bler": _f(ent["bler"], 4),
                                                   "thr": round(ent["threshold_db"], 3)},
                   checks=[{"n": e["n_prb"], "sim": e["threshold_sim_db"], "model": e["threshold_model_db"],
                            "tbs": e["tbs"], "C": e["C"], "snr": e["snr_db"], "bler": e["bler"]} for e in checks],
                   params=params, delta=round(d, 3), kappa=round(k, 3), thr52=round(thr52, 3),
                   fit=None if fit is None else {k2: fit[k2] for k2 in ("C", "bg", "Kp", "Z", "tbs", "threshold_sim_db",
                                                                         "threshold_model_db")},
                   summary={"model": data["sizes"]["model_error_db"], "curve": data["sizes"]["reference_curve_error_db"],
                            "n": len(data["sizes"]["entries"])})
    elif what == "fading":
        fad = data["fading"]
        ents = fad["entries"]
        e = min((x for x in ents if x["qm"] == qm), key=lambda x: abs(x["rate1024"] - r1024))
        thr = next(a["threshold_sim_db"] for a in data["awgn"] if a["qm"] == e["qm"] and a["rate1024"] == e["rate1024"])
        Re = Fraction(e["rate1024"]).limit_denominator(4096) / 1024
        xs = np.round(np.arange(-1.5, 1.51, 0.05), 2)
        out.update(entry={"qm": e["qm"], "rate": e["rate1024"], "C": e["C"], "drops": e["drops"],
                          "errors": e["tb_errors"], "beta": e["beta"], "beta_raw": e["beta_raw"],
                          "acc": e["accuracy"], "thr": round(thr, 3)},
                   x=_f(xs, 2), awgn=_sig(mi.bler(thr + xs, e["qm"], Re), 4), per_qm=fad["per_qm"],
                   lines=fad["beta_lines"], settings=fad["settings"], total_drops=int(sum(x["drops"] for x in ents)),
                   betas={str(q): {"rate": [x["rate1024"] for x in ents if x["qm"] == q],
                                   "miesm": [x["beta_raw"]["miesm"] for x in ents if x["qm"] == q],
                                   "eesm": [x["beta_raw"]["eesm"] for x in ents if x["qm"] == q],
                                   "info_m": [x["information"]["miesm"] for x in ents if x["qm"] == q]}
                          for q in sorted({x["qm"] for x in ents})},
                   spread={k: {"rate": [x["rate1024"] for x in ents if x["qm"] == e["qm"]],
                               "sigma": [x["accuracy"][k]["sigma_db"] for x in ents if x["qm"] == e["qm"]],
                               "bias": [x["accuracy"][k]["bias_db"] for x in ents if x["qm"] == e["qm"]]}
                           for k in ("miesm", "eesm", "capacity", "linear")},
                   median={k: {"sigma": round(float(np.median([x["accuracy"][k]["sigma_db"] for x in ents])), 3),
                               "bias": round(float(np.median([x["accuracy"][k]["bias_db"] for x in ents])), 3)}
                           for k in ents[0]["accuracy"]})
    elif what == "harq":
        n = AB.REFERENCE_N_RE
        thr = mi.threshold(qm, R)
        grid = np.round(np.arange(thr - 8.0, thr + 1.01, 0.25), 2)
        res = {}
        for mode, rvs in (("chase", (0, 0, 0, 0)), ("ir", (0, 2, 3, 1))):
            after = []
            bits = []
            for s0 in grid:
                blk, row, nb = None, [], []
                for rv in rvs:
                    if blk is not None and blk.bler < 1e-7 and bits:   # decoded already: nothing to add
                        row.append(0.0)
                        continue
                    blk = mi.transmit(np.full(n, s0), qm, R if blk is None else None, previous=blk, rv=rv)
                    row.append(blk.bler)
                    nb.append(int(blk.cb_bits.sum()))
                after.append(row)
                bits.append(nb)
            res[mode] = {"after": [_sig(a, 4) for a in np.array(after).T], "bits": bits[0]}
        def same(e):
            return e["qm"] == qm and abs(e["rate1024"] - r1024) < 0.01

        h, he = data["harq"], data.get("harq_equal", {"entries": []})
        hf = data.get("harq_fading", {"entries": []})
        out.update(grid=_f(grid, 2), thr=round(thr, 3), res=res, checks=[e for e in h["entries"] if same(e)],
                   equal=[{"mode": e["mode"], "snr": e["snr_db"], "sim": e["bler_both_sim"], "model": e["bler_combined_model"],
                           "thr_sim": e["threshold_sim_db"], "thr_model": e["threshold_model_db"]}
                          for e in he["entries"] if same(e)],
                   all=[{"qm": e["qm"], "rate": e["rate1024"], "mode": e["mode"], "first": e["first_offset_db"],
                         "sim": e["threshold2_sim_db"], "model": e["threshold2_model_db"]} for e in h["entries"]],
                   all_equal=[{"qm": e["qm"], "rate": e["rate1024"], "mode": e["mode"], "sim": e["threshold_sim_db"],
                               "model": e["threshold_model_db"]} for e in he["entries"]],
                   fading=[{"mode": e["mode"], "tb": e["tb"], "first": e["fail_first"], "sim": e["fail_both"],
                            "model": e["predicted_both"], "bias": e["bias_db"], "centre": e["centre_db"]}
                           for e in hf["entries"] if same(e)],
                   summary={m: {"retx": h[m], "equal": he.get(m, {}).get("model_error_db"),
                                "fading": hf.get(m, {}).get("bias_db")} for m in ("chase", "ir")},
                   tbs=int(mi.transmit(np.full(n, thr), qm, R).tbs), G=n * qm, first=float(first_db))
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --------------------------------------------------------------------------- Link 3.0 module 1: 6G waveforms
_WF_SCEN = {"train": ("C", 300e-9, 4e9, 15e3), "rich": ("A", 1000e-9, 4e9, 15e3), "thz": ("D", 10e-9, 140e9, 960e3)}
_WF_MAIN = ("ofdm", "dfts-ofdm", "otfs", "afdm")
_WF_MCS = {"2,1/2": (2, Fraction(1, 2), [2, 6, 10, 14, 18, 22]), "4,1/2": (4, Fraction(1, 2), [6, 10, 14, 18, 22, 26]),
           "4,3/4": (4, Fraction(3, 4), [10, 14, 18, 22, 26, 30]), "6,2/3": (6, Fraction(2, 3), [14, 18, 22, 26, 30, 34])}
_WF_PN = {"38.808": ("38.808-bs", "38.808-set2"), "38.808-set1": ("38.808-bs", "38.808-set1")}


def _wf_setup(scenario, speed_kmh, grid, phase_noise="none"):
    """Frame size, prefix, channel source, AFDM parameters and the Doppler the pilots plan for."""
    from propagon.link import waveforms as W
    M, N = (int(v) for v in str(grid).lower().split("x"))
    if scenario == "paper":                      # Bemani et al.: delays 0, 1, 2 samples, Doppler up to 2 chirp spacings
        scs = 15e3
        fs = M * scs
        src = W.jakes_channel(3, 2 * fs / (M * N), delays=np.array([0.0, 1.0, 2.0]) / fs)
        return {"M": M, "N": N, "scs": scs, "cp": 4, "src": src, "afdm": {"alpha_max": 2, "xi": 0}, "fc": 4e9,
                "doppler": src.max_doppler, "fd": src.max_doppler, "max_delay": 2}
    model, ds, fc, scs = _WF_SCEN[scenario]
    src = W.tdl_channel(model, ds, fc, float(speed_kmh) / 3.6)
    fs = M * scs
    # the pilots also plan for the phase noise's drift within a frame (it looks like Doppler)
    plan = src.max_doppler if phase_noise == "none" else max(src.max_doppler, 0.02 * scs)
    alpha = int(np.ceil(plan / (fs / (M * N)) - 1e-9))
    return {"M": M, "N": N, "scs": scs, "cp": int(np.ceil(src.max_delay * fs)) + 1, "src": src,
            "afdm": {"alpha_max": alpha, "xi": 1}, "fc": fc, "doppler": plan, "fd": src.max_doppler,
            "max_delay": int(np.ceil(src.max_delay * fs))}


def _wf_make(kind, s):
    from propagon.link import waveforms as W
    return W.waveform(kind, s["M"], s["N"], s["scs"], s["cp"], **(s["afdm"] if kind == "afdm" else {}))


def _wf_pool(a, size=128):
    """Max-pool a matrix (dB) to at most ``size`` per side for display."""
    k = int(np.ceil(max(a.shape) / size))
    if k <= 1:
        return a
    r, c = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:r, :c].reshape(r // k, k, c // k, k).max(axis=(1, 3))


def _wf_db(p, floor):
    v = 10 * np.log10(np.maximum(p, 1e-300))
    return np.maximum(v, v.max() - floor)


def _wf_frames(W, s, kind, snr_db, seed):
    """Every waveform on one channel drop: effective channels, SINR per symbol, pilots and estimates."""
    wfs = [_wf_make(k, s) for k in W.KINDS]
    fs = wfs[0].sample_rate
    times = np.arange(max(w.n_samples for w in wfs)) / fs
    ch = s["src"](times, np.random.default_rng([seed, 0]))
    n0 = 10 ** (-float(snr_db) / 10)
    pct = np.arange(0, 100.01, 2.0)
    rows, cdf, out = [], {}, {}
    for i, w in enumerate(wfs):
        g_ = np.random.default_rng([seed, 1 + i])
        taps, g = W.frame_taps(w, ch, n_samples=w.n_samples)
        K = W.core_channel(w, taps, g)
        H = W.effective_from_core(w, K)
        R = H.shape[0]
        _, sl = W.LMMSE(H)(np.zeros((R, w.n)), n0)
        det = W._auto_detector(w)
        if det == "one-tap":
            su = W.one_tap(H, np.zeros((R, w.n)), n0)[1]
        elif det == "fde":
            su = W.fde(w, K, np.zeros((R, w.n_core)), n0)[1]
        else:
            su = sl
        sl_db, su_db = 10 * np.log10(sl), 10 * np.log10(su)
        cdf[w.name] = {"x": _f(np.percentile(sl_db, pct), 2)}
        if det != "lmmse":
            cdf[w.name]["usual"] = _f(np.percentile(su_db, pct), 2)
        lay = W.pilot_layout(w, s["max_delay"], s["doppler"])
        x = lay.pilot.copy()
        x[lay.data] = (g_.choice([-1.0, 1.0], lay.data.size) + 1j * g_.choice([-1.0, 1.0], lay.data.size)) / np.sqrt(2)
        rc = W.apply_taps(w.modulate(x), taps, g)
        r = rc + np.sqrt(n0 / 2) * (g_.standard_normal(rc.shape) + 1j * g_.standard_normal(rc.shape))
        y = w.demodulate(r)
        est = W.estimate_paths(w, y, lay, n0, s["max_delay"], s["doppler"])
        e0 = est if est.n_paths else W.DDPaths(np.zeros((R, 1)), [0.0], [0.0])
        tp, gp = e0.taps(times[:w.n_samples], fs)
        if tp.shape[1] != R:
            tp = np.repeat(tp, R, axis=1)
        Hh = W.effective_from_core(w, W.core_channel(w, tp, gp))
        nmse = float(np.sum(np.abs(Hh - H) ** 2) / np.sum(np.abs(H) ** 2))
        rows.append({"name": w.name, "kind": w.kind, "describe": w.describe(), "n": w.n, "samples": w.n_samples,
                     "us": round(w.duration * 1e6, 1), "prefix": round(100 * w.prefix_overhead, 1),
                     "pilots": round(100 * lay.overhead, 1), "data": int(lay.data.size),
                     "sinr": round(float(10 * np.log10(np.mean(sl))), 2), "p10": round(float(np.percentile(sl_db, 10)), 2),
                     "receiver": det, "usual": round(float(10 * np.log10(np.mean(su))), 2),
                     "nmse": round(10 * np.log10(max(nmse, 1e-30)), 1), "paths": int(est.n_paths)})
        if w.kind == kind:
            hm = _wf_pool(_wf_db(np.abs(H[0]) ** 2, 50.0))
            step = w.n / hm.shape[0]
            if w.kind in ("afdm", "ocdm"):
                N = w.n
                sh = np.roll(np.abs(y[0]) ** 2, N // 2)
                ypil = np.roll(np.abs(w.demodulate(W.apply_taps(w.modulate(lay.pilot), taps, g))[0]) ** 2, N // 2)
                rx = {"line": True, "x": list(range(-(N // 2), N - N // 2)), "y": _f(_wf_db(sh, 60.0), 2),
                      "pilot": _f(_wf_db(np.maximum(ypil, 1e-300), 60.0), 2),
                      "guard": [int(v) for v in (np.setdiff1d(np.arange(N), lay.data) + N // 2) % N - N // 2]}
            else:
                gy = w.grid(np.abs(y[0]) ** 2)
                rx = {"line": False, "z": [_f(rw, 1) for rw in _wf_db(gy, 50.0)], "rows": gy.shape[0], "cols": gy.shape[1]}
            out = {"hm": [_f(rw, 1) for rw in hm], "hm_step": step, "rx": rx,
                   "est": {"delay": _f(est.delay * 1e6, 4), "doppler": _f(est.doppler, 1),
                           "power": _f(10 * np.log10(np.maximum(np.mean(np.abs(est.gain) ** 2, axis=0), 1e-30)), 1)},
                   "layout": {"pilots": int(np.count_nonzero(lay.pilot)), "guards": int(w.n - lay.data.size -
                                                                                     np.count_nonzero(lay.pilot)),
                              "obs": int(lay.obs.size), "boost": round(float(20 * np.log10(np.max(np.abs(lay.pilot)))), 1)
                              + 0.0 if np.any(lay.pilot) else None}}
    if isinstance(ch, W.DDPaths):
        truth = {"delay": _f(ch.delay * 1e6, 4), "doppler": _f(ch.doppler, 1),
                 "power": _f(10 * np.log10(np.mean(np.abs(ch.gain) ** 2, axis=0)), 1), "kind": "paths"}
    else:
        p = np.mean(np.abs(np.asarray(ch.coeff)) ** 2, axis=(0, 1, 2))
        truth = {"delay": _f(np.asarray(ch.delays)[0] * 1e6, 4), "power": _f(10 * np.log10(np.maximum(p, 1e-30)), 1),
                 "doppler": None, "kind": "taps"}
    out.update(rows=rows, cdf=cdf, pct=_f(pct / 100, 2), truth=truth)
    return out


def waveforms(what="frames", scenario="train", speed_kmh=500.0, grid="16x8", kind="afdm", snr_db=20.0, mcs="4,3/4",
              receiver="auto", estimation="perfect", phase_noise="none", frames=30, wset="main", scheme="qpsk",
              pilots="off", seed=1):
    """Link 3.0 module 1: 6G waveforms (OFDM, DFT-s-OFDM, zero-tail DFT-s-OFDM, OTFS, CP-OTFS,
    AFDM, OCDM) on doubly dispersive channels.

    ``what="frames"``: one channel drop through every waveform: the effective channel of ``kind``,
    the post-detection SINR of every symbol (LMMSE with the channel known, and each waveform's
    usual receiver), the received frame with pilots and the delay-Doppler paths found from them.
    ``"link"``: LDPC-coded block error rate, throughput and channel estimation error against SNR
    (``mcs``, ``receiver``, ``estimation``, ``phase_noise``).  ``"paper"``: the AFDM paper's
    check (Bemani et al. 2023, Fig. 9a): uncoded QPSK, 256 symbols, three paths, LMMSE.
    ``"papr"``: the PAPR of every waveform's frames (``scheme``, with or without ``pilots``).
    """
    from propagon.link import waveforms as W
    t0 = time.time()
    seed = int(seed)
    frames = int(min(max(int(frames), 1), 400))
    pn = str(phase_noise)
    if what == "paper":
        scenario, grid = "paper", "16x16"
    s = _wf_setup(scenario, speed_kmh, grid, pn if what == "link" else "none")
    fs = s["M"] * s["scs"]
    out = {"version": L.__version__, "what": what, "scenario": scenario, "grid": [s["M"], s["N"]], "scs": s["scs"],
           "cp": s["cp"], "fs_mhz": round(fs / 1e6, 4), "fd": round(float(s["fd"]), 1),
           "fd_scs": round(float(s["fd"] / s["scs"]), 4), "max_delay": s["max_delay"],
           "delay_us": round(float(s["src"].max_delay * 1e6), 3), "alpha": s["afdm"]["alpha_max"], "xi": s["afdm"]["xi"],
           "fc_ghz": s["fc"] / 1e9}
    if what == "frames":
        out.update(_wf_frames(W, s, kind, snr_db, seed), kind=kind, snr=float(snr_db))
    elif what in ("link", "paper"):
        if what == "paper":
            wfs = [W.OFDM(16, 16, 15e3, 4), W.AFDM.ocdm(16, 16, 15e3, 4), W.OTFS(16, 16, 15e3, 4),
                   W.AFDM(16, 16, 15e3, 4, alpha_max=2)]
            snr = np.arange(0.0, 30.01, 2.5)
            res = W.run_waveforms(wfs, s["src"], snr, coded=False, n_frames=frames, detector="lmmse", rng=seed)
        else:
            qm, R, snr = _WF_MCS[mcs]
            kinds = _WF_MAIN if wset == "main" else W.KINDS
            wfs = [_wf_make(k, s) for k in kinds]
            imp = None
            if pn != "none":
                tx, rx = _WF_PN[pn]
                imp = L.Impairments(fc=s["fc"], tx_phase_noise=tx, rx_phase_noise=rx, phase_noise_f_lo=1e3)
            res = W.run_waveforms(wfs, s["src"], snr, mcs=(qm, R), n_frames=frames, detector=receiver,
                                  estimation=estimation, max_delay=s["max_delay"], max_doppler=s["doppler"],
                                  impairments=imp, rng=seed)
            out.update(qm=qm, rate=str(R), estimation=estimation, receiver=receiver, pn=pn)
        out["snr"] = _f(snr, 2)
        out["res"] = [{"name": n, "detector": r.detector, "bler": _f(r.bler, 4), "ber": _sig(np.maximum(r.ber, 0), 4),
                       "sinr": _f(r.sinr_db, 2), "tput": _f(r.throughput, 4),
                       "nmse": None if r.estimation == "perfect" else _f(r.nmse_db, 2), "tbs": int(r.tbs),
                       "data": int(r.n_data), "n": int(r.waveform.n), "samples": int(r.waveform.n_samples),
                       "pilots": round(100 * r.pilot_overhead, 1), "overhead": round(100 * r.overhead, 1),
                       "peak": round(r.peak_throughput, 4), "frames": [int(v) for v in r.frames],
                       "describe": r.waveform.describe()} for n, r in res.items()]
    elif what == "papr":
        lv = np.round(np.arange(0.0, 16.01, 0.1), 2)
        n_fr = 4000
        rows, ccdf = [], {}
        env = None
        for i, k in enumerate(W.KINDS):
            w = _wf_make(k, s)
            lay = W.pilot_layout(w, s["max_delay"], s["doppler"]) if pilots == "on" else None
            _, cc = W.papr_ccdf(w, scheme, n_fr, levels_db=lv, layout=lay, rng=[seed, i])
            ccdf[w.name] = _sig(cc, 4)
            at = [float(lv[int(np.argmax(cc < p))]) if np.any(cc < p) else None for p in (0.5, 1e-2, 1e-3)]
            rows.append({"name": w.name, "kind": k, "median": at[0], "p1": at[1], "p01": at[2],
                         "pilots": round(100 * (lay.overhead if lay is not None else 0.0), 1),
                         "boost": None if lay is None or not np.any(lay.pilot) else
                         round(float(20 * np.log10(np.max(np.abs(lay.pilot)))), 1) + 0.0})
            if k == kind:
                from propagon.link.modulation import bits_per_symbol, modulate
                g_ = np.random.default_rng([seed, 99])
                la = lay if lay is not None else W.no_pilots(w)
                x = la.pilot.copy()
                b = g_.integers(0, 2, la.data.size * bits_per_symbol(scheme), dtype=np.int8)
                x[la.data] = modulate(b, scheme)
                so = W.oversample(w.modulate(x), 4)
                p = np.abs(so) ** 2
                p = p / p.mean()
                env = {"t": _f(np.arange(p.size) / (4 * fs) * 1e6, 3), "p": _f(10 * np.log10(np.maximum(p, 1e-3)), 2),
                       "papr": round(float(10 * np.log10(p.max())), 2), "name": w.name}
        out.update(levels=_f(lv, 2), ccdf=ccdf, rows=rows, env=env, frames=n_fr, scheme=scheme, pilots=pilots)
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --------------------------------------------------------------------------- Link 3.0 module 2: sensing waveforms
_SN_FC, _SN_SCS = 28e9, 120e3
# scenes: range (m), range rate (m/s, positive away), angle (deg), radar cross-section (dBsm); the SNR of every
# echo follows the radar equation relative to the strongest (R^-4 and the cross-section), except "pair"
_SN_SCENES = {"three": [(42.0, -15.0, 20.0, 0.0), (70.0, 8.0, -10.0, 2.7), (160.0, 30.0, 35.0, 15.2)],
              "street": [(18.0, -1.4, -35.0, -5.0), (35.0, 13.9, 12.0, 10.0), (48.0, -16.7, 28.0, 10.0),
                         (66.0, 0.0, -20.0, 5.0), (92.0, 22.2, 5.0, 20.0), (130.0, -25.0, -8.0, 10.0)],
              "pair": [(30.0, 10.0, 0.0, None), (55.0, -12.0, 0.0, None)]}
_SN_PAIR_DB = (0.0, -29.0)                   # the masking pair: a strong echo and one 29 dB weaker
_SN_NAMES = {"three": ["car", "cyclist", "truck"], "street": ["pedestrian", "car", "car", "pole", "truck", "car"],
             "pair": ["strong target", "weak target"]}


def _sn_targets(scene, snr_db):
    """The scene's targets with the strongest echo at ``snr_db`` per sample."""
    from propagon.link import sensing as S
    rows = _SN_SCENES[scene]
    if scene == "pair":
        rel = list(_SN_PAIR_DB)
    else:
        rel = [float(S.radar_snr_db(r, rcs)) for r, _, _, rcs in rows]
    top = max(rel)
    return [S.RadarTarget(r, v, a, float(snr_db) + p - top) for (r, v, a, _), p in zip(rows, rel)]


def _sn_grid(grid):
    M, N = (int(v) for v in str(grid).lower().split("x"))
    return M, N


def _sn_cut_threshold(S, rd, ks, ls, p_fa):
    """CFAR threshold (dB over the noise) of map cells (ks, ls), as detect_targets uses it."""
    import math
    od, orr = rd.oversample
    guard, train = (math.ceil(2 * od), 2 * int(orr)), (math.ceil(4 * od), 8 * int(orr))
    thr = S._os_threshold(rd.power, np.asarray(ks), np.asarray(ls), guard, train, rd.n_rx, p_fa, 0.75)
    return 10 * np.log10(np.maximum(thr / (rd.n_rx * rd.noise), 1e-30))


def _sn_noise_median_db(S, n_rx):
    """Median (dB) of a noise-only map cell: a sum of ``n_rx`` unit exponentials over ``n_rx``."""
    lo, hi = 0.0, 2.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if float(S._gamma_q(int(n_rx), n_rx * m)) > 0.5 else (lo, m)
    return round(float(10 * np.log10(0.5 * (lo + hi))), 2)


def _sn_map_out(rd, vmax, floor=-5.0):
    """Map SNR (dB over the noise) with rows of ascending velocity, cropped to |v| <= vmax."""
    v = rd.velocity[::-1]
    z = rd.snr_db[::-1]
    keep = np.abs(v) <= vmax
    z = np.maximum(z[keep], floor)
    return {"z": [_f(rw, 1) for rw in z], "v": _f(v[keep], 2), "r": _f(rd.range, 2)}


def _sn_map(S, W, scene, kind, processing, scheme, grid, n_rx, snr_db, p_fa, seed):
    M, N = _sn_grid(grid)
    w = W.waveform(kind, M, N, _SN_SCS)
    if processing != "matched" and not w._per_block:
        return {"error": f"{w.name} has one prefix per frame, so it has no per-block (cyclic or reciprocal) "
                         "processing: use the matched filter"}
    fs = w.sample_rate
    res = S.sensing_resolution(w, _SN_FC)
    tg = _sn_targets(scene, snr_db)
    rng = np.random.default_rng([seed, 0])
    s = w.modulate(S.random_symbols(scheme, w.n, rng))
    paths = S.radar_paths(tg, _SN_FC, n_rx, rng=rng)
    phases = np.angle(paths.gain[0])
    fixed = [S.RadarTarget(t.range, t.velocity, t.angle, t.snr_db, p) for t, p in zip(tg, phases)]
    y = S.radar_echo(w, s, paths, 1.0, rng=[seed, 1])
    max_range = 200.0
    Q = -(-w.n_samples // (w.n_sub + w.n_cp)) if processing == "matched" else w.n_blocks
    ov = 4 if fs < 15e6 else 2
    rd = S.range_doppler(w, s, y, processing, 1.0, max_range=max_range, n_doppler=max(2 * Q, 64), oversample=ov,
                         fc=_SN_FC)
    cells = S.detect_targets(rd, p_fa)
    est = S.estimate_targets(w, s, y, rd, cells, _SN_FC, 1.0, p_fa=p_fa)
    match = S._associate(est, fixed, _SN_FC, res, n_rx)
    crb = S.sensing_crb(w, s, fixed, _SN_FC, 1.0, n_rx, n_out=y.shape[1])
    used = {id(e) for e in match.values()}
    rows = []
    for i, t in enumerate(fixed):
        e = match.get(i)
        rows.append({"name": _SN_NAMES[scene][i], "range": t.range, "velocity": t.velocity, "angle": t.angle,
                     "snr": round(t.snr_db, 1), "int": round(float(t.snr_db + 10 * np.log10(w.n)), 1),
                     "found": e is not None,
                     "est": None if e is None else [round(float(e.range), 3), round(float(e.velocity), 3),
                                                    round(float(e.angle), 2)],
                     "crb": [float(f"{c:.3g}") if np.isfinite(c) else None for c in crb[i]]})
    extra = [{"range": round(float(e.range), 2), "velocity": round(float(e.velocity), 2), "snr": round(float(e.snr_db), 1)}
             for e in est if id(e) not in used]
    vmax = min(150.0, res["max_velocity"])
    out = {"map": _sn_map_out(rd, vmax), "rows": rows, "extra": extra,
           "est": {"r": _f([e.range for e in est], 2), "v": _f([e.velocity for e in est], 2)}}
    # cuts through the weakest target: along range at its velocity, along velocity at its range
    iw = int(np.argmin([t.snr_db for t in fixed]))
    tw = fixed[iw]
    k = int(np.argmin(np.abs(rd.velocity - tw.velocity)))
    li = int(np.argmin(np.abs(rd.range - tw.range)))
    nl = rd.power.shape[1]
    snr = rd.snr_db
    vel = rd.velocity
    order = np.argsort(vel)
    keep = order[np.abs(vel[order]) <= vmax]
    out["cut_r"] = {"x": _f(rd.range, 2), "y": _f(snr[k], 2), "thr": _f(_sn_cut_threshold(S, rd, [k] * nl, range(nl), p_fa), 2),
                    "v": round(float(vel[k]), 2)}
    out["cut_v"] = {"x": _f(vel[keep], 2), "y": _f(snr[keep, li], 2),
                    "thr": _f(_sn_cut_threshold(S, rd, keep, [li] * keep.size, p_fa), 2), "r": round(float(rd.range[li]), 2)}
    out["weak"] = iw
    out.update(wave=w.name, describe=w.describe(), n=w.n, samples=w.n_samples, us=round(w.duration * 1e6, 1),
               fs_mhz=round(fs / 1e6, 3), res={k_: round(float(v_), 3) for k_, v_ in res.items()},
               peak=round(float(snr.max()), 1), median=round(float(np.median(snr)), 1), gain=round(float(10 * np.log10(w.n)), 1),
               found=len(match), n_targets=len(fixed), detections=len(est), max_range=max_range,
               noise_median=_sn_noise_median_db(S, n_rx))
    return out


def _sn_accuracy(S, W, wset, scheme, processing, n_rx, frames, p_fa, seed):
    kinds = ("ofdm", "dfts-ofdm", "otfs", "afdm") if wset == "main" else ("ofdm", "dfts-ofdm", "cp-otfs", "otfs", "afdm", "ocdm")
    wfs = [W.waveform(k, 64, 32, _SN_SCS) for k in kinds]
    tg = [S.RadarTarget(60.0, 15.0, 20.0 if n_rx > 1 else 0.0, -10.0)]
    shift = 2.5 * round(10 * np.log10(n_rx) / 2.5)          # more antennas: the same curves at lower SNR
    snr = np.array([-25.0, -22.5, -20.0, -17.5, -15.0, -10.0, -5.0]) - shift
    res = S.run_sensing(wfs, tg, snr, _SN_FC, scheme, n_rx, processing, frames, p_fa=p_fa, rng=seed)

    def nan(a):
        return [None if not np.isfinite(v) else float(f"{v:.4g}") for v in np.asarray(a, float).ravel()]

    out = []
    for name, r in res.items():
        out.append({"name": name, "processing": r.processing, "pd": _f(r.pd[:, 0], 3), "fa": _f(r.false_alarms, 3),
                    "rmse_r": nan(r.rmse[:, 0, 0]), "crb_r": nan(r.crb[:, 0, 0]),
                    "rmse_v": nan(r.rmse[:, 0, 1]), "crb_v": nan(r.crb[:, 0, 1]),
                    "rmse_a": nan(r.rmse[:, 0, 2]), "crb_a": nan(r.crb[:, 0, 2])})
    w0 = wfs[0]
    reso = S.sensing_resolution(w0, _SN_FC)
    return {"snr": _f(snr, 2), "res": out, "frames": int(frames), "target": [tg[0].range, tg[0].velocity, tg[0].angle],
            "describe": w0.describe(), "fs_mhz": round(w0.sample_rate / 1e6, 3), "n": w0.n,
            "gain": round(float(10 * np.log10(w0.n)), 1), "reso": {k: round(float(v), 3) for k, v in reso.items()}}


def _sn_sidelobes(S, W, kind, scheme, activity, frames, seed):
    kinds = ("ofdm", "dfts-ofdm", "cp-otfs", "otfs", "afdm", "ocdm")
    rows, lag = [], None
    for i, k in enumerate(kinds):
        w = W.waveform(k, 64, 8, _SN_SCS)
        th = S.ranging_sidelobes_theory(w, scheme, activity) * w.n
        mc = S.ranging_sidelobes(w, scheme, frames, activity, rng=[seed, i]) * w.n
        a2 = S.ranging_sidelobes_theory(w, kurtosis=2.0)[1:].mean() * w.n
        a3 = S.ranging_sidelobes_theory(w, kurtosis=3.0)[1:].mean() * w.n
        rows.append({"name": w.name, "kind": k, "theory": round(float(th[1:].mean()), 4) + 0.0,
                     "mc": round(float(mc[1:].mean()), 4) + 0.0,
                     "lags": int(th.size), "at2": round(float(a2), 4), "slope": round(float(a3 - a2), 4),
                     "psl": None if th[1:].mean() < 1e-9 else round(float(10 * np.log10(th[0] / th[1:].mean())), 1)})
        if k == kind:
            lag = {"x": list(range(1, th.size)), "theory": _f(th[1:], 4), "mc": _f(mc[1:], 4), "name": w.name}
    marks = [{"name": n, "mu4": round(S.symbol_kurtosis(sc, a), 3)} for n, sc, a in
             (("QPSK", "qpsk", 1.0), ("16QAM", "16qam", 1.0), ("64QAM", "64qam", 1.0), ("256QAM", "256qam", 1.0),
              ("Gaussian", "gaussian", 1.0), ("QPSK, half the symbols", "qpsk", 0.5))]
    return {"rows": rows, "lag": lag, "mu4": round(S.symbol_kurtosis(scheme, activity), 3), "marks": marks,
            "frames": int(frames), "n": 512, "scheme": scheme, "activity": activity}


_SN_TGT = {"vehicle": ("vehicle", 0.0), "vehicle-5": ("vehicle-5", 0.0), "human": ("human", 0.0)}


def _sn_isac(S, W, scenario, target, distance, speed_kmh, power_dbm, removal, p_fa, seed):
    from propagon.antenna import AntennaArray
    from propagon.isac import ISACSimulation, SensingNode, SensingTarget
    w = W.waveform("ofdm", 256, 32, _SN_SCS)
    fs = w.sample_rate
    kind, alt = _SN_TGT[target]
    h = {"UMi": 10.0, "UMa": 25.0, "RMa": 35.0}[scenario]
    ang = np.deg2rad(20.0)
    pos = [float(distance) * np.cos(ang), float(distance) * np.sin(ang), alt]
    sim = ISACSimulation(scenario, _SN_FC, seed=seed)
    trp = SensingNode([0, 0, h], "trp", array=AntennaArray.omni("V"))
    tgt = SensingTarget(pos, kind, velocity=(-float(speed_kmh) / 3.6, 0, 0))
    ch = sim.run(trp, None, [tgt], background=True)
    noise = S.thermal_noise_dbm(fs, 7.0)
    p, comp = S.isac_paths(ch, tx_power_dbm=float(power_dbm), noise_dbm=noise)
    s = w.modulate(S.random_symbols("qpsk", w.n, np.random.default_rng([seed, 1])))
    y = S.radar_echo(w, s, p, 1.0, rng=[seed, 2])
    max_range = 300.0
    Q = -(-w.n_samples // (w.n_sub + w.n_cp))
    kw = {"max_range": max_range, "n_doppler": 2 * Q, "oversample": 2, "fc": _SN_FC}
    rd0 = S.range_doppler(w, s, y, "matched", 1.0, **kw)
    yc = S.remove_static(w, s, y, max_range=max_range)[0] if removal == "ls" else y
    rd = S.range_doppler(w, s, yc, "matched", 1.0, mti=(removal == "mti"), **kw)
    est = S.estimate_targets(w, s, yc, rd, S.detect_targets(rd, p_fa), _SN_FC, 1.0, p_fa=p_fa)
    g = np.mean(np.abs(p.gain) ** 2, axis=0)
    t_ = comp == 0
    rr = S.C * np.asarray(p.delay) / 2
    vv = -S.C * np.asarray(p.doppler) / (2 * _SN_FC)
    it = np.flatnonzero(t_)
    top = it[np.argsort(-g[it])[:12]] if it.size else it
    link = ch.info["links"][0]
    geo = float(np.linalg.norm(np.asarray(pos) - np.array([0, 0, h])))
    radial = float(np.dot(np.asarray(tgt.velocity), (np.asarray(pos) - np.array([0, 0, h])) / geo))
    hit = [e for e in est if abs(e.range - geo) < 6.0 and abs(e.velocity - radial) < 6.0]
    vmax = 60.0
    k = int(np.argmin(np.abs(rd.velocity - radial)))
    nl = rd.power.shape[1]
    cut = {"x": _f(rd.range, 2), "before": _f(rd0.snr_db[k], 2), "after": _f(rd.snr_db[k], 2),
           "thr": _f(_sn_cut_threshold(S, rd, [k] * nl, range(nl), p_fa), 2), "v": round(float(rd.velocity[k]), 2)}
    return {"before": _sn_map_out(rd0, vmax), "after": _sn_map_out(rd, vmax), "cut": cut,
            "est": {"r": _f([e.range for e in est], 2), "v": _f([e.velocity for e in est], 2),
                    "snr": _f([e.snr_db for e in est], 1)},
            "truth": {"r": _f(rr[top], 2), "v": _f(vv[top], 2), "p": _f(10 * np.log10(np.maximum(g[top], 1e-30)), 1)},
            "target_db": round(float(10 * np.log10(max(g[t_].sum(), 1e-30))), 1) if it.size else None,
            "background_db": round(float(10 * np.log10(max(g[~t_].sum(), 1e-30))), 1),
            "paths": int(p.n_paths), "target_paths": int(it.size), "los": bool(link["los_tx"]),
            "range": round(geo, 2), "radial": round(radial, 2), "found": len(hit), "detections": len(est),
            "peak_before": round(float(rd0.snr_db.max()), 1), "peak_after": round(float(rd.snr_db.max()), 1),
            "median_before": round(float(np.median(rd0.snr_db)), 1), "median_after": round(float(np.median(rd.snr_db)), 1),
            "noise_dbm": round(noise, 1), "describe": w.describe(), "fs_mhz": round(fs / 1e6, 3), "h": h,
            "v_res": round(float(S.sensing_resolution(w, _SN_FC)["velocity_resolution"]), 2),
            "kind": kind, "gain": round(float(10 * np.log10(w.n)), 1)}


def sensing(what="map", scene="three", kind="ofdm", processing="matched", scheme="qpsk", grid="256x32", n_rx=4,
            snr_db=-8.0, p_fa=1e-5, wset="main", frames=12, activity=1.0, scenario="UMi", target="vehicle",
            distance=40.0, speed_kmh=72.0, power_dbm=40.0, removal="ls", seed=1):
    """Link 3.0 module 2: sensing waveforms (joint communication and sensing), monostatic radar at 28 GHz with
    120 kHz subcarriers on the frames of the 6G waveforms.

    ``what="map"``: one data frame, a scene of targets (``scene``), the range-Doppler map of ``kind`` with
    ``processing``, CFAR detections (``p_fa``), maximum-likelihood estimates against the truth and the
    Cramer-Rao bound, and cuts through the weakest target with the threshold.  ``"accuracy"``: detection
    probability and RMSE against the bound versus SNR for several waveforms (``wset``, ``frames``).
    ``"sidelobes"``: the mean ranging sidelobe of random data per lag and per waveform, theory and Monte Carlo
    (Liu et al., arXiv:2407.06691).  ``"isac"``: a TR 38.901 Clause 7.9 ISAC channel (a TRP senses one target
    over the static background), the map before and after the static background is removed.
    """
    from propagon.link import sensing as S
    from propagon.link import waveforms as W
    t0 = time.time()
    seed = int(seed)
    p_fa = float(p_fa)
    out = {"version": L.__version__, "what": what, "fc_ghz": _SN_FC / 1e9, "scs_khz": _SN_SCS / 1e3, "p_fa": p_fa}
    if what == "map":
        r = _sn_map(S, W, scene, kind, processing, scheme, grid, int(n_rx), float(snr_db), p_fa, seed)
        out.update(scene=scene, kind=kind, processing=processing, scheme=scheme, n_rx=int(n_rx), snr=float(snr_db))
    elif what == "accuracy":
        r = _sn_accuracy(S, W, wset, scheme, processing, int(n_rx), int(min(max(int(frames), 1), 100)), p_fa, seed)
        out.update(scheme=scheme, processing=processing, n_rx=int(n_rx))
    elif what == "sidelobes":
        r = _sn_sidelobes(S, W, kind, scheme, float(activity), int(min(max(int(frames), 20), 1000)), seed)
    elif what == "isac":
        r = _sn_isac(S, W, scenario, target, float(distance), float(speed_kmh), float(power_dbm), removal, p_fa, seed)
        out.update(scenario=scenario, target=target, removal=removal, power=float(power_dbm))
    else:
        return {"error": f"unknown mode {what}"}
    if "error" in r:
        return r
    out.update(r)
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --------------------------------------------------------------------------------------------
# Link 3.0 module 3: neural receivers
_NX_RX = {}
_NX_MCS = {"qpsk": (2, 5, 9), "16qam": (10, 13, 16), "64qam": (17, 20, 24)}   # TS 38.214 Table 5.1.3.1-1
_NX_RATE = {"low": 0, "mid": 1, "high": 2}
_NX_SNR0 = {"qpsk": (-4.0, -1.0, 3.0), "16qam": (3.0, 6.0, 9.0), "64qam": (9.0, 12.0, 16.0)}   # first SNR shown
_NX_NAMES = {"perfect": "perfect CSI", "lmmse": "LMMSE + MMSE", "ls": "LS + MMSE", "neural": "neural"}


def _nx_receiver(scheme):
    from propagon.link import neural as N
    if scheme not in _NX_RX:
        _NX_RX[scheme] = N.load_receiver(scheme)
    return _NX_RX[scheme]


def _nx_pdsch(dmrs):
    return L.SharedChannel(dmrs=L.DMRSConfig(additional_position=int(dmrs)))


def _nx_sweep(N, rx, axis, model, ds, dmrs, snr_db, speed_kmh, slots, seed):
    pd = _nx_pdsch(dmrs)
    xs = [0, 30, 60, 120, 250, 500] if axis == "speed" else ([0, 4, 8, 12, 16, 20, 24] if rx.qm <= 4 else
                                                            [4, 8, 12, 16, 20, 24, 28])
    if rx.qm == 2 and axis == "snr":
        xs = [-4, 0, 4, 8, 12, 16]
    series = {k: [] for k in _NX_NAMES}
    for i, x in enumerate(xs):
        v, s = (x, snr_db) if axis == "speed" else (speed_kmh, x)
        r = N.evaluate_receivers(rx, pdsch=pd, n=slots, model=model, delay_spread=ds, speed=v / 3.6, snr_db=s,
                                 rng=[seed, i])
        for k in series:
            series[k].append(round(max(r[k]["bmd_rate"], -0.05), 4))
    return {"x": xs, "series": series}


def _nx_slot(N, rx, model, ds, dmrs, snr_db, speed_kmh, slots, seed):
    pd = _nx_pdsch(dmrs)
    c = L.Carrier(n_rb=6, scs_khz=30)
    r = N.evaluate_receivers(rx, c, pd, n=slots, model=model, delay_spread=ds, speed=speed_kmh / 3.6, snr_db=snr_db,
                             rng=[seed, 99])
    per = {k: [None if not np.isfinite(v) else round(float(v), 4) for v in r[k]["per_symbol"]] for k in _NX_NAMES}
    # one slot: the bit-metric rate of every resource element, LMMSE against neural
    b = N.training_batch(rx, c, pd, 1, [seed, 7], (model,), (ds, ds), (speed_kmh / 3.6,) * 2, 4e9, (snr_db, snr_db),
                         classical=True)
    sg = b["sg"]
    kk, ll = sg._order()
    bits = b["bits"][0][kk, ll]
    lm = N.classical_llr(b["y"][0], sg, rx.scheme, "lmmse")[:, 0]
    nr = rx.logits(b["features"])[0][kk, ll]
    maps = {}
    for name, Lr in (("lmmse", lm * 2 ** N._best_log_scale(lm, bits)), ("neural", nr * 2 ** N._best_log_scale(nr, bits))):
        z = np.where(bits > 0, Lr, -Lr)
        rate = 1 - np.logaddexp(0.0, z).mean(axis=1) / np.log(2)        # per RE, averaged over its bits
        grid = np.full((sg.data.shape[0], c.symbols_per_slot), np.nan)
        grid[kk, ll] = rate
        maps[name] = [[None if not np.isfinite(v) else round(float(max(v, -1.0)), 3) for v in row] for row in grid.T]
    H = b["H"][0][:, :, 0, 0]                                           # (symbol, subcarrier), first antenna
    # what the DM-RS cannot see: the true channel against its noise-free interpolation in time from the DM-RS
    # symbols (linear between them, held flat outside, as the classical estimators do)
    dm = [int(s) for s in sg.dmrs_symbols]
    pos = np.interp(np.arange(H.shape[0]), dm, np.arange(len(dm)))
    i0 = np.floor(pos).astype(int)
    i1, f = np.minimum(i0 + 1, len(dm) - 1), (pos - i0)[:, None]
    held = (1 - f) * H[dm][i0] + f * H[dm][i1]
    miss = np.abs(H - held) ** 2 / np.mean(np.abs(H) ** 2)
    return {"symbols": list(range(c.symbols_per_slot)), "per_symbol": per,
            "dmrs_symbols": dm, "maps": maps,
            "miss_db": [[round(float(10 * np.log10(max(v, 1e-5))), 2) for v in row] for row in miss],
            "phase": [round(float(np.angle(H[s, 36] * np.conj(H[sg.dmrs_symbols[0], 36]))), 3)
                      for s in range(c.symbols_per_slot)],
            "summary": {k: round(r[k]["bmd_rate"], 4) for k in _NX_NAMES},
            "ber": {k: round(r[k]["ber"], 5) for k in _NX_NAMES}}


def _nx_link(rx, model, ds, dmrs, speed_kmh, slots, seed, rate):
    c = L.Carrier(n_rb=6, scs_khz=30)
    pd = _nx_pdsch(dmrs)
    tdl = cdl.TDL.from_3gpp(model, delay_spread=ds)

    def drop(g):
        return tdl.channel(fc=4e9, speed=speed_kmh / 3.6, times=L.channel_times(c), n_rx=rx.n_rx, rng=g)
    i = _NX_RATE.get(rate, 1)
    mcs = _NX_MCS[rx.scheme][i]
    qm, R = L.mcs(mcs, "qam64")
    snrs = [_NX_SNR0[rx.scheme][i] - 3 + 3 * k for k in range(6)]
    out = {"snr": snrs, "bler": {}, "blocks": {}, "tbs": None, "mcs": int(mcs), "qm": int(qm),
           "rate": round(float(R), 4), "slots": slots}
    for name in ("perfect", "lmmse", "neural"):
        kw = {"receiver": rx} if name == "neural" else {"estimator": name}
        res = L.run_coded(c, mcs, "qam64", snrs, channel_factory=drop, n_blocks=slots, pdsch=pd, rng=seed,
                          target_errors=max(2, slots // 2), **kw)
        out["bler"][name] = _f(res.bler, 4)
        out["blocks"][name] = [int(b) for b in res.blocks]
        out["tbs"] = int(res.tbs)
    return out


def neural(what="speed", scheme="16qam", model="A", ds_ns=100.0, dmrs=0, snr_db=15.0, speed_kmh=120.0, slots=8,
           rate="mid", seed=1):
    """Link 3.0 module 3: neural receivers.  The receivers trained for Propagon Link (one layer, two receive
    antennas, 30 kHz subcarriers at 4 GHz, trained on TDL-B and TDL-C) against perfect CSI, LMMSE and LS, all on
    the same slots of a TDL channel (``model``, ``ds_ns``) with ``dmrs`` additional DM-RS positions.

    ``what="speed"`` / ``"snr"``: the BMD rate (bits per coded bit a decoder can reach with the LLRs) against
    speed or SNR.  ``"slot"``: the BMD rate of every OFDM symbol and, on one slot, of every resource element for
    LMMSE and the neural receiver, with the channel.  ``"link"``: the coded BLER of an MCS (``rate`` low, mid or
    high for the modulation) on 6 PRBs for perfect CSI, LMMSE and the neural receiver (an SNR point stops after
    ``slots / 2`` block errors).
    ``"training"``: how the receiver learned (its training history) and its validation table.
    """
    from propagon.link import neural as N
    t0 = time.time()
    seed = int(seed)
    rx = _nx_receiver(scheme)
    ds = float(ds_ns) * 1e-9
    slots = int(min(max(int(slots), 2), 64))
    out = {"version": L.__version__, "what": what, "scheme": rx.scheme, "model": model, "ds_ns": float(ds_ns),
           "dmrs": int(dmrs), "snr": float(snr_db), "speed": float(speed_kmh), "slots": slots,
           "params": int(rx.n_params), "stages": int(rx.stages), "training": rx.info.get("training", {})}
    if what in ("speed", "snr"):
        out.update(_nx_sweep(N, rx, what, model, ds, int(dmrs), float(snr_db), float(speed_kmh), slots, seed))
    elif what == "slot":
        out.update(_nx_slot(N, rx, model, ds, int(dmrs), float(snr_db), float(speed_kmh), slots, seed))
    elif what == "link":
        out.update(_nx_link(rx, model, ds, int(dmrs), float(speed_kmh), slots, seed, rate))
    elif what == "training":
        out["history"] = rx.info.get("history", {})
        out["validation"] = rx.info.get("validation", [])
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --- Link 3.0 module 4 (Link 3.0.0): satellite links ----------------------------------------------------
_NT_ALT = {"300": 300e3, "600": 600e3, "1200": 1200e3, "8000": 8000e3}


def _nt_req(key):
    from propagon.link import ntn as NT
    table, i = str(key).split(":")
    return NT.pusch_requirements(table)[int(i)]


def _nt_live(NT, key, n_tb, receiver, seed):
    """One TS 38.108 requirement simulated live, from 7 dB below the required SNR up to it."""
    from propagon.link.conformance import check_frc
    r = _nt_req(key)
    n_tb = int(min(max(int(n_tb), 4), 200))
    snr = np.round(r.snr_db + np.arange(-7.0, 0.01, 1.0), 2)
    res = NT.run(r, snr, n_tb=n_tb, rng=np.random.default_rng([int(seed), 6]),
                 estimator=_RECEIVERS.get(str(receiver), "lmmse"))
    rep = r.target_bler is not None
    target = r.target_bler if rep else r.fraction / 100
    s = NT.snr_at_bler(res, target) if rep else res.snr_at(target)
    at = float(res.residual_bler[-1] if rep else res.throughput[-1])
    chk = check_frc(r.frc)
    f = r.frc
    return {"req": r.as_dict(), "kind": r.kind, "target": r.target,
            "frc": {"name": f.name, "table": f.table, "n_rb": f.n_rb, "scs": f.scs_khz, "symbols": f.n_symbols,
                    "dmrs_symbols": f.n_dmrs_symbols, "qm": f.qm, "rate": f.code_rate_1024,
                    "check": {k: [int(a), int(b)] for k, (a, b) in chk.items() if a is not None}},
            "snr": _f(snr, 2), "tput": _f(res.throughput, 4), "bler1": _f(res.bler_first, 4),
            "resid": _f(res.residual_bler, 4), "tx": _f(res.transmissions, 3),
            "crossing": None if np.isnan(s) else (None if s == -np.inf else round(float(s), 2)),
            "below": bool(s == -np.inf), "margin": None if not np.isfinite(s) else round(float(r.snr_db - s), 2),
            "at_req": round(at, 4), "passed": bool(at <= target if rep else at >= target),
            "tbs": int(res.tbs), "G": int(res.G), "code_blocks": int(res.code_blocks), "n_tb": n_tb,
            "receiver": str(receiver), "doppler": res.settings["max_doppler_hz"], "aggregation": r.aggregation,
            "bundling": r.bundling, "rv": res.settings["rv"][:4 * r.aggregation]}


def _nt_pass(NT, altitude_km, max_el, fc_ghz, update_ms, hold, ppm, ue, gnss_m):
    alt = _NT_ALT.get(str(altitude_km), 600e3)
    fc = float(fc_ghz) * 1e9
    T = NT.visible_time(alt, float(max_el), 10.0)
    times = np.linspace(-T, T, 241)
    v, known = (float(x) for x in str(ue).split(","))
    link = NT.service_link(alt, fc, times=times, max_elevation_deg=float(max_el), ue_velocity=(v, 0.0, 0.0))
    kw = dict(gnss_error_m=float(gnss_m), ephemeris_error_m=float(gnss_m), ephemeris_velocity_error_mps=0.01 * float(gnss_m),
              rng=1, ue_velocity_known=bool(known), frequency_error_ppm=float(ppm))
    p = NT.precompensate(link, update_interval_s=float(update_ms) / 1e3, hold=str(hold), **kw)
    rows = []
    for name, u, h in [("continuous", 0.0, "zero"), ("every 10 ms, held", 0.01, "zero"), ("every 100 ms, held", 0.1, "zero"),
                       ("every 1 s, held", 1.0, "zero"), ("every 1 s, extrapolated", 1.0, "linear")]:
        q = NT.precompensate(link, update_interval_s=u, hold=h, **kw).summary()
        rows.append({"case": name, "cfo": round(q["max_abs_cfo_hz"], 1), "rms": round(q["rms_cfo_hz"], 1),
                     "timing": round(q["max_abs_timing_us"], 3)})
    s = p.summary()
    return {"t": _f(times, 2), "el": _f(link.elevation_deg, 2), "doppler_khz": _f(link.doppler_hz / 1e3, 3),
            "rate": _f(link.doppler_rate_hz_s, 2), "rtt_ms": _f(link.rtt_s * 1e3, 3),
            "cfo": _f(p.residual_cfo_hz, 2), "timing_us": _f(p.residual_timing_s * 1e6, 4),
            "summary": {k: round(float(x), 3) for k, x in s.items()}, "rows": rows,
            "visible_s": round(2 * T, 1), "fc": fc, "altitude_km": alt / 1e3, "max_el": float(max_el),
            "ppm_of_fc": round(float(np.max(np.abs(link.doppler_hz))) / fc * 1e6, 2)}


def _nt_bundle(NT, snr_db, fd_hz, n, seed):
    """Channel estimation over a bundle of four slots (G-FR1-NTN-A3-7, 6 PRBs, one antenna, NTN-TDLA100
    delays) with a residual frequency offset: per slot, bundled ignoring the offset, bundled with the
    offset estimated from the DM-RS, bundled with it known."""
    from propagon.link import channel as _ch
    from propagon.link.conformance import _freq_response, pusch_slot
    from propagon.link.dmrs import slot_grid
    from propagon.link.estimation import estimate_bundle, estimate_channel
    from propagon.link.modulation import modulate, random_bits
    req = NT.pusch_requirements("8.2.5.2-1", n_rx=1)[0]
    car, ch = pusch_slot(req.frc, mapping="A")
    sg = slot_grid(car, ch)
    tdl, _ = NT.ntn_channel("NTN-TDLA100-200")
    t_sym = car.symbol_times(1, where="centre")
    K = 4
    times = np.concatenate([a * 1e-3 + t_sym for a in range(K)])
    f = car.subcarrier_frequencies()
    n0 = 10 ** (-float(snr_db) / 10)
    offs = np.array([0.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0])
    keys = ("slot", "ignored", "estimated", "known")
    err = {k: np.zeros(offs.size) for k in keys}
    fo_hat = np.zeros((offs.size, int(n)))
    dm = np.zeros(14, bool)
    dm[list(sg.dmrs_symbols)] = True
    for b in range(int(n)):
        rng = np.random.default_rng([int(seed), 11, b])
        c0 = tdl.channel(times=times, max_doppler=float(fd_hz), n_rx=1, n_tx=1, rng=rng).coeff
        xs = [modulate(random_bits(sg.n_data_re * 2, rng), "qpsk") for _ in range(K)]
        ws = [rng.standard_normal((2, 1, f.size, 14)) for _ in range(K)]
        for i, fo in enumerate(offs):
            c = c0 * np.exp(2j * np.pi * fo * times)[:, None, None, None]
            ys, Hs = [], []
            for a in range(K):
                H = _freq_response(c[a * 14:(a + 1) * 14], tdl.taps()[0], f)
                y = _ch.apply_channel_freq(sg.map(xs[a][None]), H)
                ys.append(y + np.sqrt(n0 / 2) * (ws[a][0] + 1j * ws[a][1]))
                Hs.append(H[..., 0])                                  # (14, K, R)
            ests = {"slot": [estimate_channel(y, sg) for y in ys],
                    "ignored": estimate_bundle(ys, sg, list(range(K)), float(fd_hz)),
                    "estimated": estimate_bundle(ys, sg, list(range(K)), float(fd_hz), frequency_offset="estimate"),
                    "known": estimate_bundle(ys, sg, list(range(K)), float(fd_hz), frequency_offset=float(fo))}
            fo_hat[i, b] = ests["estimated"][0].frequency_offset
            for k in keys:
                e = 0.0
                for x, H in zip(ests[k], Hs):
                    He = x.H[..., 0]                                      # (symbols, K, R), zero off the allocation
                    on = (He != 0) & ~dm[:, None, None]
                    e += float(np.mean(np.abs(He - H)[on] ** 2))
                err[k][i] += e / K
    return {"offsets": _f(offs, 1), "nmse_db": {k: _f(10 * np.log10(err[k] / int(n)), 2) for k in keys},
            "fo_mean": _f(np.mean(fo_hat, axis=1), 1), "fo_std": _f(np.std(fo_hat, axis=1), 1),
            "snr": float(snr_db), "fd": float(fd_hz), "bundles": int(n), "frc": req.frc.name,
            "dmrs_symbols": [int(s_) for s_ in sg.dmrs_symbols]}


def _nt_harq(NT, elevation_deg, scs_khz):
    alts = np.unique(np.concatenate([np.round(np.geomspace(300e3, 35786e3, 40), -3), [600e3, 1200e3, 8000e3]]))
    out = {"alt_km": _f(alts / 1e3, 0), "el": float(elevation_deg), "scs": int(scs_khz)}
    for pay in ("regenerative", "transparent"):
        h = [NT.harq_round_trip(a, float(elevation_deg), scs_khz=int(scs_khz), payload=pay) for a in alts]
        out[pay] = {"rtt_ms": _f([x["rtt_s"] * 1e3 for x in h], 3), "need": [int(x["processes_needed"]) for x in h],
                    "s16": _f([x["share"][16] for x in h], 4), "s32": _f([x["share"][32] for x in h], 4)}
    rows = []
    for name, a in [("LEO 600 km", 600e3), ("LEO 1200 km", 1200e3), ("MEO 8000 km", 8000e3), ("GEO", 35786e3)]:
        for pay in ("regenerative", "transparent"):
            x = NT.harq_round_trip(a, float(elevation_deg), scs_khz=int(scs_khz), payload=pay)
            rows.append({"orbit": name, "payload": pay, "rtt_ms": round(x["rtt_s"] * 1e3, 2), "need": int(x["processes_needed"]),
                         "s16": round(x["share"][16], 3), "s32": round(x["share"][32], 3)})
    out["rows"] = rows
    return out


def satellite(what="live", req="8.2.5.2-1:0", n_tb=20, receiver="lmmse", altitude_km="600", max_el=90.0, fc_ghz=2.0,
              update_ms=0.0, hold="zero", ppm=0.0, ue="0,1", gnss_m=0.0, snr_db=0.0, fd_hz=10.0, bundles=6,
              elevation_deg=30.0, scs_khz=15, seed=1):
    """Link 3.0 module 4: satellite links.  ``what="live"``: one TS 38.108 PUSCH requirement of the satellite
    access node simulated live.  ``"pass"``: Doppler, Doppler rate and delay of the service link along a pass
    and what the UE's pre-compensation leaves.  ``"bundling"``: channel estimation over a DM-RS bundle with a
    residual frequency offset.  ``"harq"``: the HARQ round trip and the share of slots 16 or 32 processes fill."""
    from propagon.link import ntn as NT
    t0 = time.time()
    out = {"version": L.__version__, "what": what}
    if what == "live":
        out.update(_nt_live(NT, req, n_tb, receiver, seed))
    elif what == "pass":
        out.update(_nt_pass(NT, altitude_km, max_el, fc_ghz, update_ms, hold, ppm, ue, gnss_m))
    elif what == "bundling":
        out.update(_nt_bundle(NT, snr_db, fd_hz, int(min(max(int(bundles), 1), 40)), seed))
    elif what == "harq":
        out.update(_nt_harq(NT, elevation_deg, scs_khz))
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --- Link 3.0 module 4 (Link 3.0.0): RIS-assisted links --------------------------------------------------
_RI_TX = np.array([30.0, -20.0, 10.0])            # base station, 37 m from the surface
_RI_RX = np.array([5.0, 4.0, 1.5])                # two-antenna UE, 6.6 m from the surface
_RI_FC = 28e9


def _ri_surface(n):
    from propagon.ris import RIS
    n = int(min(max(int(n), 4), 64))
    return RIS(position=[0, 0, 3.0], rows=n, cols=n, fc=_RI_FC)


def _ri_block(block):
    return float("inf") if str(block) == "none" else float(block)


def _ri_link(R, n, block, n_rb=12, rx=None, times=None, scale="ideal"):
    car = L.Carrier(n_rb=int(n_rb), scs_khz=120)
    b = _ri_block(block)
    return R.ris_channel(_ri_surface(n), _RI_TX, _RI_RX if rx is None else rx, car, times=times,
                         direct=None if np.isinf(b) else "los", direct_loss_db=0.0 if np.isinf(b) else b,
                         n_rx=2, scale=scale), car


def _ri_map(R, n, block, bits):
    """Received power over the floor (UE height) with the surface focused on the UE, against a far-field
    beam steered in the UE's direction, at the carrier."""
    import copy
    rc, _ = _ri_link(R, n, block, n_rb=1, scale=1.0)
    v = R.configure(rc, bits=None if str(bits) == "none" else int(bits))
    s = _ri_surface(n)
    u_i = (_RI_TX - s.position) / np.linalg.norm(_RI_TX - s.position)
    u_r = (_RI_RX - s.position) / np.linalg.norm(_RI_RX - s.position)
    st = copy.copy(s)
    st.steer(u_i, u_r, bits=None if str(bits) == "none" else int(bits))
    v_st = np.exp(1j * st.phase)
    xs, ys = np.linspace(0.0, 10.0, 51), np.linspace(-1.0, 9.0, 51)
    P = np.array([[x, y, _RI_RX[2]] for y in ys for x in xs])
    surf = copy.copy(s)
    surf.phase = np.zeros(s.n_cells)
    g, _ = surf.cascade(np.repeat(_RI_TX[None], len(P), 0), P, _RI_FC)          # (points, M)
    lam = 299_792_458.0 / _RI_FC
    b = _ri_block(block)
    d = np.linalg.norm(P - _RI_TX, axis=1)
    hd = 0.0 if np.isinf(b) else lam / (4 * np.pi * d) * 10 ** (-b / 20) * np.exp(-2j * np.pi * d / lam)
    db = lambda h: 10 * np.log10(np.abs(h) ** 2 + 1e-30)
    m_focus, m_steer = db(hd + g @ v), db(hd + g @ v_st)
    # along the line from the surface through the UE
    r = np.linspace(1.0, 16.0, 121)
    Q = s.position + r[:, None] * (_RI_RX - s.position) / np.linalg.norm(_RI_RX - s.position)
    gq, _ = surf.cascade(np.repeat(_RI_TX[None], len(Q), 0), Q, _RI_FC)
    dq = np.linalg.norm(Q - _RI_TX, axis=1)
    hq = 0.0 if np.isinf(b) else lam / (4 * np.pi * dq) * 10 ** (-b / 20) * np.exp(-2j * np.pi * dq / lam)
    ref = rc.gain_db(v)
    rand = np.exp(2j * np.pi * np.random.default_rng(0).random(s.n_cells))
    side = s.rows * lam / 2
    rcw, _ = _ri_link(R, n, block, n_rb=24, scale=1.0)                       # the gains over 24 PRBs
    vw = R.configure(rcw, bits=None if str(bits) == "none" else int(bits))
    return {"x": _f(xs, 2), "y": _f(ys, 2), "focus": [_f(m_focus[i * xs.size:(i + 1) * xs.size] - ref, 1) for i in range(ys.size)],
            "steer": [_f(m_steer[i * xs.size:(i + 1) * xs.size] - ref, 1) for i in range(ys.size)],
            "r": _f(r, 2), "line_focus": _f(db(hq + gq @ v) - ref, 2), "line_steer": _f(db(hq + gq @ v_st) - ref, 2),
            "ue": _f(_RI_RX, 2), "ue_dist": round(float(np.linalg.norm(_RI_RX - s.position)), 2),
            "fraunhofer": round(float(2 * (np.sqrt(2) * side) ** 2 / lam), 1),
            "gains": {"configured": round(rcw.gain_db(vw), 2), "steered": round(rcw.gain_db(v_st), 2),
                      "random": round(rcw.gain_db(rand), 2),
                      "off": round(rcw.gain_db(np.zeros(s.n_cells)), 2) if not np.isinf(b) else None,
                      "unblocked": round(rcw.gain_db(np.zeros(s.n_cells)) + b, 2) if not np.isinf(b) else None}}


def _ri_size(R, block):
    """Gain against the number of cells, on the link (with the selected direct path) and for the surface's
    path alone, and the loss of b-bit phases (surface alone, and on the link)."""
    from propagon.ris import ris_power_far_field
    sizes = [8, 12, 16, 24, 32, 48]
    out = {"n": sizes, "cont": [], "alone": [], "b1": [], "b2": [], "b3": [], "lb1": [], "lb2": [], "lb3": [], "ff": []}
    blocked = not np.isinf(_ri_block(block))

    def gains(rc):
        g0 = rc.gain_db(R.configure(rc, sweeps=1))
        return g0, [round(g0 - rc.gain_db(R.configure(rc, bits=b, sweeps=1)), 3) for b in (1, 2, 3)]

    for n in sizes:
        g_a, l_a = gains(_ri_link(R, n, "none", n_rb=1, scale=1.0)[0])
        g_l, l_l = gains(_ri_link(R, n, block, n_rb=1, scale=1.0)[0]) if blocked else (g_a, l_a)
        out["cont"].append(round(g_l, 2))
        out["alone"].append(round(g_a, 2))
        for b in (1, 2, 3):
            out[f"b{b}"].append(l_a[b - 1])
            out[f"lb{b}"].append(l_l[b - 1])
        ff = R.ris_channel(_ri_surface(n), [80.0, 0, 3.0], [40.0, 0.5, 3.0], L.Carrier(n_rb=1, scs_khz=120), direct=None, scale=1.0)
        out["ff"].append([round(ff.gain_db(R.configure(ff, sweeps=1)), 2),
                          round(float(10 * np.log10(ris_power_far_field(_ri_surface(n), 80.0, 40.0))), 2)])
    b = _ri_block(block)
    rc, _ = _ri_link(R, 8, block, n_rb=1, scale=1.0)
    out["off"] = None if np.isinf(b) else round(rc.gain_db(np.zeros(rc.n_cells)), 2)
    out["unblocked"] = None if np.isinf(b) else round(out["off"] + b, 2)
    out["wz"] = {str(b): round(float(R.quantisation_loss_db(b)), 3) for b in (1, 2, 3)}
    return out


_RI_SCHEMES = [("dft", (1, 1)), ("dft", (2, 2)), ("dft", (4, 4)), ("dft", (8, 8)), ("hadamard", (4, 4)), ("onoff", (4, 4))]


def _ri_train(R, n, block, bits, seed):
    rc, _ = _ri_link(R, n, block, n_rb=12)
    snrs = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    b = None if str(bits) == "none" else int(bits)
    ideal = rc.gain_db(R.configure(rc, bits=b))
    out = {"snr": snrs, "schemes": [], "ideal": round(ideal, 2)}
    for kind, grp in _RI_SCHEMES:
        if grp[0] > rc.ris.rows:
            continue
        loss, err, T = [], [], 0
        for s_ in snrs:
            e = R.estimate_cascaded(rc, s_, kind=kind, group=grp, rng=np.random.default_rng([int(seed), 7]))
            loss.append(round(ideal - rc.gain_db(e.configure(bits=b, sweeps=1)), 2))
            err.append(round(e.nmse_db, 2))
            T = e.n_symbols
        out["schemes"].append({"kind": kind, "group": list(grp), "symbols": int(T), "loss": loss, "nmse": err})
    cb = R.steering_codebook(rc.ris, _RI_TX, 32, 16, bits=b)
    sw = []
    for s_ in snrs:
        j, _, true = R.sweep(rc, cb, s_, rng=np.random.default_rng([int(seed), 8]))
        sw.append(round(ideal - float(10 * np.log10(true[j])), 2))
    out["sweep"] = {"symbols": int(len(cb)), "loss": sw}
    return out


def _ri_coded(R, n, block, bits, kind, group, pilot_snr, seed):
    from propagon.link.dmrs import DMRSConfig, SharedChannel
    rc, car = _ri_link(R, n, block, n_rb=12)
    b = None if str(bits) == "none" else int(bits)
    g = tuple(int(x) for x in str(group).split("x"))
    cb = R.steering_codebook(rc.ris, _RI_TX, 32, 16, bits=b)
    rng = np.random.default_rng([int(seed), 9])
    est = R.estimate_cascaded(rc, float(pilot_snr), kind=str(kind), group=g, rng=rng)
    configs = {"ideal": R.configure(rc, bits=b),
               "trained": est.configure(bits=b, sweeps=1),
               "sweep": cb[R.sweep(rc, cb, float(pilot_snr), rng=rng)[0]]}
    pd = SharedChannel(link="downlink", mapping="A", start_symbol=0, n_symbols=14, ports=(0,),
                       dmrs=DMRSConfig(additional_position=1), rnti=1, n_id=0)
    snr = np.arange(-4.0, 10.1, 2.0)
    out = {"snr": _f(snr, 1), "bler": {}, "gain": {}, "symbols": {"trained": int(est.n_symbols), "sweep": int(len(cb))}}
    for name, v in configs.items():
        r = L.run_coded(car, mcs_index=10, table="qam64", snr_db=snr, channel=rc.channel(v, 0), normalize=False,
                        n_blocks=8, pdsch=pd, estimator="lmmse", rng=int(seed), target_errors=4)
        out["bler"][name] = _f(r.bler, 4)
        out["gain"][name] = round(rc.gain_db(v), 2)
        out["tbs"] = int(r.tbs) if hasattr(r, "tbs") else None
    off = rc.gain_db(np.zeros(rc.n_cells)) if np.isfinite(_ri_block(block)) else None
    out["gain"]["off"] = None if off is None else round(off, 2)
    return out


def _ri_loop(R, n, block, bits, kind, group, period_ms, speed, seed):
    t = np.arange(0.0, 2.0, 0.02)
    rx = np.stack([np.full_like(t, 5.0), 4.0 - float(speed) + float(speed) * t, np.full_like(t, 1.5)], 1)
    rc, _ = _ri_link(R, n, block, n_rb=1, rx=rx, times=t)
    b = None if str(bits) == "none" else int(bits)
    g = tuple(int(x) for x in str(group).split("x"))
    per = max(1, int(round(float(period_ms) / 20.0)))
    spb = 14 * 160                                          # symbols per 20 ms step at 120 kHz
    cb = R.steering_codebook(rc.ris, _RI_TX, 32, 16, bits=b)
    rows = {}
    for name, kw in [("fixed", dict(method="fixed")), ("ideal", dict(method="ideal", period=per)),
                     ("trained", dict(method="estimate", period=per, kind=str(kind), group=g)),
                     ("sweep", dict(method="sweep", period=per, codebook=cb))]:
        r = R.run_loop(rc, 10.0, bits=b, symbols_per_step=spb, rng=np.random.default_rng([int(seed), 10]), **kw)
        s = r.summary()
        rows[name] = {"snr": _f(r.snr_db, 2), "rate": _f(r.rate, 3), "loss": round(s["mean_loss_db"], 2),
                      "mean_rate": round(s["rate"], 3), "net": round(s["net_rate"], 3), "overhead": round(100 * s["overhead"], 3),
                      "updates": int(s["updates"]), "symbols": int(r.settings["n_symbols"])}
        ideal_db = r.ideal_db
    return {"t": _f(t, 2), "ideal_db": _f(ideal_db, 2), "rows": rows, "period_ms": per * 20, "speed": float(speed)}


def surface(what="map", n=32, block="30", bits="none", kind="dft", group="4x4", pilot_snr=10.0, period_ms=100.0,
            speed=1.5, seed=1):
    """Link 3.0 module 4: a link through a reconfigurable intelligent surface (an n x n surface of
    half-wavelength cells at 28 GHz, the base station 37 m away, a two-antenna UE 6.6 m away, the direct path
    weakened by ``block`` dB).  ``what``: ``"map"`` (power over the floor, focused against steered),
    ``"size"`` (gain against the surface size and b-bit phases), ``"train"`` (training and estimation of the
    cascaded channel against the pilot SNR), ``"link"`` (the coded link with the surface configured each way),
    ``"loop"`` (the UE walks while the surface is reconfigured)."""
    from propagon.link import ris as R
    t0 = time.time()
    out = {"version": L.__version__, "what": what, "n": int(n), "block": str(block), "bits": str(bits)}
    if what == "map":
        out.update(_ri_map(R, n, block, bits))
    elif what == "size":
        out.update(_ri_size(R, block))
    elif what == "train":
        out.update(_ri_train(R, n, block, bits, seed))
    elif what == "link":
        out.update(_ri_coded(R, n, block, bits, kind, group, pilot_snr, seed))
    elif what == "loop":
        out.update(_ri_loop(R, n, block, bits, kind, group, period_ms, speed, seed))
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --------------------------------------------------------------------------- Link 3.2: more codes
def _bpsk(c, ebno_db, rate, rng):
    """Channel LLRs (ln P0/P1) of BPSK on AWGN at Eb/N0 for code rate ``rate``."""
    sig2 = 1.0 / (2.0 * rate * 10 ** (ebno_db / 10.0))
    return 2.0 * ((1.0 - 2.0 * c) + rng.normal(0.0, np.sqrt(sig2), c.shape)) / sig2


def _fc_family(k, rate):
    """The codes compared at about the same k and rate: name -> (encode, decode, true rate)."""
    from propagon.link import conv, turbo
    fam = {}
    n_target = int(round(k / rate))
    cc = conv.conv_code(rate, 7)
    fam["conv"] = ("Convolutional K = 7, Viterbi",
                   lambda u: conv.conv_encode(u, cc, "zero"),
                   lambda y: conv.viterbi_decode(y, cc, "zero"), k / (cc.n * (k + 6)))
    tc = turbo.turbo_code(k, rate=rate)
    fam["turbo"] = ("LTE turbo, 6 iterations",
                    lambda u: turbo.turbo_encode(u, tc),
                    lambda y: turbo.turbo_decode(y, tc, 6), tc.rate)
    n_l = 2 * int(np.ceil(n_target / 2))
    fam["ldpc"] = ("5G LDPC, 20 iterations",
                   lambda u: L.sch_encode(u, k / n_l, n_l, 2),
                   lambda y: L.sch_decode(y, k, k / n_l, 2, max_iter=20).bits, k / n_l)
    pc = L.polar_code(k + 11, n_target)

    def pol_enc(u):
        return L.polar_rate_match(L.polar_encode(L.crc_attach(u, "11"), pc), pc)

    def pol_dec(y):
        cand, met = L.polar_decode(L.polar_rate_recover(y, pc), pc, 8)
        bits, _ = L.select_path(cand, met, L.crc_check(cand, "11"))
        return bits[..., :k]
    fam["polar"] = ("5G polar, CRC-aided list 8", pol_enc, pol_dec, k / n_target)
    return fam


def _fc_compare(k, rate, blocks, rng):
    fam = _fc_family(k, rate)
    grid = np.round(np.arange(0.0, 6.01, 0.5), 2)
    rows = []
    for key, (name, enc, dec, R) in fam.items():
        ber, bler, xs, t = [], [], [], 0.0
        for eb in grid:
            u = rng.integers(0, 2, (blocks, k)).astype(np.int8)
            y = _bpsk(enc(u), float(eb), R, rng)
            t1 = time.time()
            d = np.asarray(dec(y))
            t += time.time() - t1
            err = d != u
            xs.append(float(eb))
            ber.append(float(err.mean()))
            bler.append(float(err.any(axis=1).mean()))
            if bler[-1] == 0:
                break
        rows.append({"id": key, "name": name, "rate": round(R, 4), "ebno": xs, "ber": _sig(ber), "bler": _sig(bler),
                     "e10": _cross(xs, bler, 0.1), "e1": _cross(xs, bler, 0.01), "ms": int(1000 * t)})
    return {"rows": rows, "k": k, "rate": rate, "blocks": blocks}


def _fc_exit(code, ebno, rng):
    from propagon.link import exitchart, linear, turbo
    out = {"code": code, "ebno": ebno}
    if code.startswith("ldpc"):
        dv, dc = (3, 6) if code == "ldpc36" else (4, 8)
        H = linear.regular_ldpc(4002 if dc == 6 else 4000, dv, dc, seed=1)
        ia, ev, ec = exitchart.ldpc_exit_curves(H, ebno, rate=1 - dv / dc, n_points=101)
        tv, tc = exitchart.ldpc_exit_trajectory(H, ebno, n_blocks=4, max_iter=40, rate=1 - dv / dc, rng=rng)
        th = None
        for e in np.arange(0.2, 3.0, 0.02):
            a, v, c = exitchart.ldpc_exit_curves(H, float(e), rate=1 - dv / dc, n_points=401)
            if (v - np.interp(a, c, a))[1:-1].min() > 0:
                th = round(float(e), 2)
                break
        out.update({"ia": _f(ia), "c1": _f(ev), "c2": _f(ec), "l1": "variable nodes", "l2": "check nodes (flipped)",
                    "tx": _f(tv), "ty": _f(tc), "threshold": th, "name": f"({dv},{dc})-regular LDPC, n = {H.shape[1]}, rate 1/2"})
    else:
        tc_ = turbo.turbo_code(2048)
        ia = np.linspace(0.0, 0.999, 16)
        ia, ie = exitchart.bcjr_exit_curve(tc_.rsc, ebno, ia, k=5000, rng=rng)
        e1, e2 = exitchart.turbo_exit_trajectory(tc_, ebno, 10, n_blocks=1, rng=rng)
        out.update({"ia": _f(ia), "c1": _f(ie), "c2": _f(ie), "l1": "decoder 1", "l2": "decoder 2 (flipped)",
                    "tx": _f(e1), "ty": _f(e2), "threshold": None, "name": "LTE turbo code (k = 2048, rate 1/3)"})
    return out


def _fc_short(code, blocks, rng):
    from propagon.link import bp, linear
    c = linear.bch_code(6, 3) if code == "bch" else linear.golay_code(True)
    grid = np.round(np.arange(1.0, 7.01, 1.0), 2) if code == "bch" else np.round(np.arange(0.0, 6.01, 1.0), 2)
    decs = [("bp", "belief propagation, 20 it."), ("osd0", "OSD order 0"), ("osd1", "OSD order 1"), ("osd2", "OSD order 2")]
    if c.k <= 16:
        decs.append(("ml", "maximum likelihood"))
    res = {d: [] for d, _ in decs}
    tms = dict.fromkeys(res, 0.0)
    for eb in grid:
        u = rng.integers(0, 2, (blocks, c.k))
        x = linear.linear_encode(u, c)
        y = _bpsk(x, float(eb), c.rate, rng)
        for d, _ in decs:
            t1 = time.time()
            if d == "bp":
                h = bp.bp_decode(y, c.H, 20).bits
            elif d == "ml":
                h = linear.ml_decode(y, c, True)
            else:
                h = linear.osd_decode(y, c, int(d[3]), True)
            tms[d] += time.time() - t1
            res[d].append(float((h != x).any(axis=1).mean()))
    return {"name": c.name, "n": c.n, "k": c.k, "d": c.d_min, "ebno": _f(grid, 2),
            "rows": [{"id": d, "name": nm, "bler": _sig(res[d]), "e1": _cross(grid, res[d], 0.01),
                      "e10": _cross(grid, res[d], 0.1),
                      "us": round(1e6 * tms[d] / (blocks * grid.size), 1)} for d, nm in decs]}


def _fc_wbp(weights, blocks, rng):
    from propagon.link import bp, linear
    c = linear.bch_code(6, 3)
    w = np.asarray(weights, dtype=np.float64)
    grid = np.round(np.arange(1.0, 7.01, 1.0), 2)
    a, b = [], []
    for eb in grid:
        x = linear.linear_encode(rng.integers(0, 2, (blocks, c.k)), c)
        y = _bpsk(x, float(eb), c.rate, rng)
        a.append(float((bp.bp_decode(y, c.H, w.shape[0]).bits != x).any(axis=1).mean()))
        b.append(float((bp.bp_decode(y, c.H, w.shape[0], weights=w).bits != x).any(axis=1).mean()))
    return {"ebno": _f(grid, 2), "bp": _sig(a), "wbp": _sig(b), "iters": int(w.shape[0]), "edges": int(w.shape[1])}


def codes(what="compare", k=256, rate=0.5, blocks=60, code="ldpc36", ebno=1.2, short="bch", weights=None, seed=1):
    """Link 3.2: more codes.  ``what``: ``"compare"`` (convolutional, turbo, LDPC and polar codes at the same
    k and rate, BER and BLER against Eb/N0), ``"exit"`` (EXIT chart of an LDPC or the turbo code with the real
    decoder's trajectory), ``"short"`` (BP against ordered-statistics decoding on BCH (63, 45) or the extended
    Golay code), ``"wbp"`` (weighted BP with weights trained by the PyTorch engine, against plain BP)."""
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    out = {"version": L.__version__, "what": what}
    if what == "compare":
        out.update(_fc_compare(int(k), float(rate), max(10, int(blocks)), rng))
    elif what == "exit":
        out.update(_fc_exit(code, float(ebno), rng))
    elif what == "short":
        out.update(_fc_short(short, max(20, int(blocks)), rng))
    elif what == "wbp":
        out.update(_fc_wbp(weights, max(50, int(blocks)), rng))
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --- Link 3.3: iterative receivers -------------------------------------------------------------
def _ir_mimo(n, R, U, scheme, n0, rng):
    from propagon.link import iterative as IT
    pts, lab = IT.points(scheme)
    idx = rng.integers(0, len(pts), (n, U))
    H = (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)
    y = np.einsum("nru,nu->nr", H, pts[idx]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    return y, H, lab[idx]


def _ir_detect(R, n, rng):
    U, sch = 4, "16qam"
    grid = np.arange(0.0, 24.01, 2.4) if R == 4 else np.arange(0.0, 16.01, 2.0)
    dets = [("lmmse", "LMMSE"), ("pic", "MMSE-PIC, 3 self-iterations"), ("ep", "EP, 10 iterations"),
            ("kbest", "K-best, 16 paths"), ("kbest64", "K-best, 64 paths")]
    ber = {d: [] for d, _ in dets}
    tms = dict.fromkeys(ber, 0.0)
    for s in grid:
        n0 = 10 ** (-s / 10)
        y, H, bits = _ir_mimo(n, R, U, sch, n0, rng)
        for d, _ in dets:
            t1 = time.time()
            if d == "lmmse":
                llr = L.detect(y, H, n0, sch, "mmse")
            elif d == "pic":
                llr = L.mmse_pic_detect(y, H, n0, sch, n_iter=3)
            elif d == "ep":
                llr = L.ep_detect(y, H, n0, sch)
            else:
                llr = L.detect(y, H, n0, sch, "kbest", k=16 if d == "kbest" else 64)
            tms[d] += time.time() - t1
            ber[d].append(float(np.mean((llr < 0) != bits[:len(llr)])))
    return {"snr": _f(grid, 2), "R": R, "U": U, "n": n,
            "rows": [{"id": d, "name": nm, "ber": _sig(ber[d]), "e3": _cross(grid, ber[d], 1e-2 if R == 4 else 1e-3),
                      "us": round(1e6 * tms[d] / (n * grid.size), 1)} for d, nm in dets]}


def _ir_idd(R, blocks, rng):
    from propagon.link import iterative as IT
    U, sch, q, n_re = 4, "16qam", 4, 288
    code = L.ldpc_block(n_re * q // 2, n_re * q, q)
    grid = {4: np.arange(1.0, 7.01, 1.5), 8: np.arange(-5.0, -0.99, 1.0), 16: np.arange(-9.0, -4.99, 1.0)}[R]
    recs = [("lmmse", "LMMSE", dict(n_idd=1)), ("ep", "EP", dict(n_idd=1, first="ep")),
            ("idd2", "IDD, 2 passes", dict(n_idd=2)), ("idd3", "IDD, 3 passes", dict(n_idd=3))]
    res = {r: [] for r, _, _ in recs}
    tms = dict.fromkeys(res, 0.0)
    for eb in grid:
        n0 = 1.0 / (10 ** (eb / 10) * q * 0.5)
        bits, x = IT.transmit_blocks(code, sch, blocks, U, rng)
        H = IT.rayleigh_mimo(blocks, n_re, R, U, rng)
        y = np.einsum("bnru,bnu->bnr", H, x) + np.sqrt(n0 / 2) * (rng.standard_normal((blocks, n_re, R)) + 1j * rng.standard_normal((blocks, n_re, R)))
        for r, _, kw in recs:
            t1 = time.time()
            bh, _ = L.idd_receive(y, H, n0, sch, code, n_bp=12, **kw)
            tms[r] += time.time() - t1
            res[r].append(float(np.any(bh != bits, -1).mean()))
    return {"ebno": _f(grid, 2), "R": R, "U": U, "k": code.k, "n": code.e, "blocks": blocks,
            "rows": [{"id": r, "name": nm, "bler": _sig(res[r]), "e10": _cross(grid, res[r], 0.1),
                      "ms": int(1000 * tms[r] / grid.size)} for r, nm, _ in recs]}


def _ir_interp(speed, rng):
    from propagon.link import pilots as P
    from propagon.link.neural import tdl_grid
    K, S, R, B = 48, 14, 4, 6
    pp = P.PilotPattern.block(K, S, 1, 2, (2, 11), rng=0)
    Ts = 1 / 30e3 * (1 + 144 / 2048)
    fd = speed / 3.6 * 3.5e9 / 299792458.0
    Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
    Rt = P.time_covariance(fd, Ts, S)
    Rs = P.spatial_covariance(R, spread_deg=10.0)
    w, V = np.linalg.eigh(Rs)
    A = V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.conj().T
    Htr = np.stack([tdl_grid("C", 300e-9, max(speed, 0.01) / 3.6, 3.5e9, np.arange(S) * Ts, np.arange(K) * 30e3, R, rng=rng)
                    for _ in range(B)])
    Htr = np.einsum("...r,sr->...s", Htr, A)
    grid = np.arange(-5.0, 25.01, 5.0)
    meth = [("nearest", "nearest neighbour"), ("linear", "linear"), ("avg", "linear, time-averaged"),
            ("lmmse", "LMMSE (frequency, time)"), ("lmmse_s", "LMMSE (space-frequency, time)")]
    res = {m: [] for m, _ in meth}
    pick = None
    Hg = np.transpose(Htr, (0, 3, 2, 1))
    for s in grid:
        n0 = 10 ** (-s / 10)
        y = Hg * pp.pilot_grid()[0] + np.sqrt(n0 / 2) * (rng.standard_normal(Hg.shape) + 1j * rng.standard_normal(Hg.shape))
        hl, el = P.ls_estimate(y, pp, n0)
        est = {"nearest": P.interpolate(hl, pp, "nearest"),
               "linear": P.interpolate(hl, pp, "linear", edges="extrapolate"),
               "avg": P.interpolate(hl, pp, "linear", time_avg=True, edges="extrapolate"),
               "lmmse": P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt),
               "lmmse_s": P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt, space_cov=Rs)}
        for m, _ in meth:
            e = np.sum(np.abs(est[m][..., 0] - Htr) ** 2) / np.sum(np.abs(Htr) ** 2)
            res[m].append(10 * np.log10(e))
        if s == 10.0:
            pick = {"true": 20 * np.log10(np.abs(Htr[0, :, :, 0]) + 1e-9),
                    "lin": 20 * np.log10(np.abs(est["linear"][0, :, :, 0, 0] - Htr[0, :, :, 0]) + 1e-9),
                    "lmmse": 20 * np.log10(np.abs(est["lmmse_s"][0, :, :, 0, 0] - Htr[0, :, :, 0]) + 1e-9)}
    return {"snr": _f(grid, 2), "speed": speed, "fd": round(fd, 1), "K": K, "S": S, "R": R,
            "rows": [{"id": m, "name": nm, "nmse": _f(res[m], 2)} for m, nm in meth],
            "maps": {k: [[round(float(v), 1) for v in row] for row in m.T] for k, m in pick.items()},
            "pilots": {"sc": [int(v) for v in pp.subcarriers[0]], "sym": [int(v) for v in pp.symbols[0]]}}


def _ir_sip(speed, rng, alpha):
    from propagon.link import iterative as IT, pilots as P
    from propagon.link.modulation import modulate
    from propagon.link.neural import tdl_grid
    K, S, R, B, q = 72, 14, 2, 16, 2
    Ts = 1 / 30e3 * (1 + 144 / 2048)
    fd = max(speed, 0.01) / 3.6 * 4e9 / 299792458.0
    Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
    Rt = P.time_covariance(fd, Ts, S)
    xp = P.qpsk_pilots(K, S, rng=1)
    pp = P.PilotPattern(K, S, [np.arange(K)], [np.array([2, 11])], [xp[:, [2, 11]].T])
    dm = pp.data_mask()
    pts = IT.points("qpsk")[0]
    grid = np.arange(0.0, 20.01, 2.5)

    def bmd(b, l):
        l = np.clip(l, -50, 50)
        return float(1 - (np.logaddexp(0, -l) * (1 - b) + np.logaddexp(0, l) * b).mean() / np.log(2))

    rows = {k: {"rate": [], "ber": []} for k in ("perfect", "pilots", "sip1", "sip3")}
    for s in grid:
        n0 = 10 ** (-s / 10)
        Hs = np.stack([np.transpose(tdl_grid("C", 300e-9, max(speed, 0.01) / 3.6, 4e9, np.arange(S) * Ts, np.arange(K) * 30e3, R,
                                             rng=rng), (2, 1, 0)) for _ in range(B)])
        w = np.sqrt(n0 / 2) * (rng.standard_normal(Hs.shape) + 1j * rng.standard_normal(Hs.shape))
        bits = rng.integers(0, 2, (B, K, S, q))
        xd = modulate(bits.reshape(-1), "qpsk").reshape(B, K, S)
        x = xd.copy()
        x[:, ~dm] = xp[~dm]
        y = Hs * x[:, None] + w
        hl, el = P.ls_estimate(y, pp, n0)
        for key, Hh in (("pilots", np.transpose(P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt)[..., 0], (0, 3, 2, 1))),
                        ("perfect", Hs)):
            hn = np.sum(np.abs(Hh) ** 2, 1)
            z = np.sum(np.conj(Hh) * y, 1) / hn
            llr = IT.logits_to_llr(-np.abs(z[..., None] - pts) ** 2 / (n0 / hn)[..., None], "qpsk", "exact")
            rows[key]["rate"].append(round(q * bmd(bits[:, dm], llr[:, dm]) * dm.mean(), 4))
            rows[key]["ber"].append(float(np.mean(((llr < 0) != bits)[:, dm])))
        ys = Hs * P.superimpose(xd, xp, alpha)[:, None] + w
        for key, it in (("sip1", 1), ("sip3", 3)):
            llr, _ = P.superimposed_receive(ys, xp, alpha, n0, "qpsk", Rf, Rt, n_iter=it)
            rows[key]["rate"].append(round(q * bmd(bits, llr), 4))
            rows[key]["ber"].append(float(np.mean((llr < 0) != bits)))
    names = {"perfect": "pilot symbols, perfect channel", "pilots": "pilot symbols, LMMSE estimate",
             "sip1": "superimposed, 1 round", "sip3": "superimposed, 3 data-aided rounds"}
    return {"snr": _f(grid, 2), "speed": speed, "alpha": alpha, "blocks": B,
            "rows": [{"id": k, "name": names[k], "rate": v["rate"], "ber": _sig(v["ber"])} for k, v in rows.items()]}


def iterative(what="detect", antennas=8, n=2000, blocks=12, speed=30.0, alpha=0.15, seed=1):
    """Link 3.3: iterative receivers.  ``what``: ``"detect"`` (uncoded 4-stream MIMO, 16-QAM: LMMSE,
    MMSE-PIC, EP, K-best), ``"idd"`` (coded, 4 users: LMMSE, EP and IDD), ``"interp"`` (pilot
    interpolation on TDL-C), ``"sip"`` (superimposed pilots against pilot symbols)."""
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    out = {"version": L.__version__, "what": what}
    if what == "detect":
        out.update(_ir_detect(int(antennas), max(200, int(n)), rng))
    elif what == "idd":
        out.update(_ir_idd(int(antennas), max(4, int(blocks)), rng))
    elif what == "interp":
        out.update(_ir_interp(float(speed), rng))
    elif what == "sip":
        out.update(_ir_sip(float(speed), rng, float(alpha)))
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


# --- Link 3.4: end-to-end learning and other channels (demo #ee) -------------------------------

def _ee_pulse(kind, span, sps, beta, window):
    from propagon.link import pulse as P
    w = None if window == "none" else window
    mk = {"rc": lambda: P.Filter.rc(span, sps, beta, w), "rrc": lambda: P.Filter.rrc(span, sps, beta, w),
          "sinc": lambda: P.Filter.sinc(span, sps, w)}[kind]
    f = mk()
    plain = {"rc": lambda: P.Filter.rc(span, sps, beta), "rrc": lambda: P.Filter.rrc(span, sps, beta),
             "sinc": lambda: P.Filter.sinc(span, sps)}[kind]()
    fr, H = f.response(2048)
    _, H0 = plain.response(2048)
    db = lambda h: 20 * np.log10(np.maximum(np.abs(h) / np.abs(h).max(), 1e-8))
    keep = fr >= 0
    # eye diagram of 16-QAM's real part after the filter (and the matched filter for RRC)
    rng = np.random.default_rng(0)
    lev = np.array([-3, -1, 1, 3]) / np.sqrt(5)
    s = lev[rng.integers(0, 4, 400)]
    x = P.convolve(P.upsample(s, sps), f.coefficients, "full")
    if kind == "rrc":
        x = P.convolve(x, f.coefficients[::-1], "full")
        d = f.length - 1
    else:
        d = f.length // 2
    g = np.sum(f.coefficients ** 2) if kind == "rrc" else np.max(np.abs(f.coefficients))
    x = x / g
    eye = []
    for k in range(20, 120):
        a = d + k * sps - sps
        seg = x[a:a + 2 * sps + 1]
        if seg.size == 2 * sps + 1:
            eye.append(_f(seg, 3))
    stop = lambda hh: float(10 * np.log10(np.sum(np.abs(hh[np.abs(fr) > 1]) ** 2) / np.sum(np.abs(hh) ** 2)))
    return {"t": _f(f.sampling_times, 3), "h": _f(f.coefficients / np.abs(f.coefficients).max(), 4),
            "f": _f(fr[keep], 3), "H": _f(db(H[keep]), 2), "H0": _f(db(H0[keep]), 2),
            "eye_t": _f((np.arange(2 * sps + 1) - sps) / sps, 3), "eye": eye, "length": f.length,
            "aclr_db": round(10 * np.log10(f.aclr()), 2), "aclr0_db": round(10 * np.log10(plain.aclr()), 2),
            "stop_db": round(stop(H), 1), "stop0_db": round(stop(H0), 1),
            "isi_db": round(10 * np.log10(max(f.isi(), 1e-30)), 1) if kind == "rrc" else None,
            "isi0_db": round(10 * np.log10(max(plain.isi(), 1e-30)), 1) if kind == "rrc" else None}


def _ee_discrete(blocks, rng):
    from propagon.link import discrete as D
    code = L.ldpc_block(576, 1152, 1)
    chans = {"bsc": (D.bsc, np.linspace(0.05, 0.12, 8)), "z": (D.z_channel, np.linspace(0.1, 0.3, 8)),
             "bec": (D.bec, np.linspace(0.3, 0.5, 8))}
    out = {}
    for name, (ch, ps) in chans.items():
        bl = []
        for p in ps:
            b = rng.integers(0, 2, (blocks, code.k))
            llr = ch(code.encode(b), p, rng, llr=True)
            _, info, _ = code.decode(np.clip(llr, -30, 30), 20)
            bl.append(float(np.mean(np.any((info < 0) != b, -1))))
        # the largest p a rate-1/2 code could carry (capacity = 1/2)
        grid = np.linspace(0, 0.6, 601)
        cap = {"bsc": D.bsc_capacity(grid), "z": np.array([D.z_capacity(g) for g in grid]), "bec": D.bec_capacity(grid)}[name]
        out[name] = {"p": _f(ps, 3), "bler": _sig(bl), "p10": _cross(ps[::-1], bl[::-1], 0.1), "limit": round(float(grid[np.argmax(cap < 0.5)]), 3)}
    g = np.linspace(0, 0.5, 51)
    out["cap"] = {"p": _f(g, 2), "bsc": _f(D.bsc_capacity(g)), "bec": _f(D.bec_capacity(g)), "z": _f(D.z_capacity(g))}
    out["k"], out["n"], out["blocks"] = code.k, code.e, blocks
    return out


def _ee_fibre(spans, dbm_list, steps, rng):
    from propagon.link import optical as O, pulse as P
    from propagon.link.constellations import Constellation
    Rs, sps = 32e9, 2
    dtn = 1 / (Rs * sps) / 1e-12
    pul = P.Filter.rrc(32, sps, 0.1)
    fib = O.SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, n_ssfm=20, sample_duration=dtn)
    amp = O.EDFA(g=np.exp(0.046 * 80), f=10 ** 0.5, dt=1 / (Rs * sps))
    c = Constellation.qam(4)

    def rx(y, s, p):
        z = pul(y, "same", conjugate=True)[..., ::sps] / np.sqrt(p)
        a = np.sum(np.conj(s) * z) / np.sum(np.abs(s) ** 2)
        z = z / a
        return z, float(10 * np.log10(np.mean(np.abs(s) ** 2) / np.mean(np.abs(z - s) ** 2)))

    res = {"cd": [], "dbp1": [], "dbpk": []}
    scat = {}
    for dbm in dbm_list:
        p = 1e-3 * 10 ** (dbm / 10)
        s = c.points[rng.integers(0, 16, (2, 1024))]
        x = pul(P.upsample(s, sps), "same")
        x = x * np.sqrt(p / np.mean(np.abs(x) ** 2))
        y = O.link(x, [fib], [amp], spans, rng)
        zc, a = rx(O.cd_compensate(y, -21.67, 80 * spans, dtn), s, p)
        z1, b = rx(O.dbp(y, fib, spans, steps_per_span=1), s, p)
        zk, k = rx(O.dbp(y, fib, spans, steps_per_span=steps), s, p)
        res["cd"].append(round(a, 2))
        res["dbp1"].append(round(b, 2))
        res["dbpk"].append(round(k, 2))
        scat[str(dbm)] = {m: {"x": _f(z[0, :500].real, 3), "y": _f(z[0, :500].imag, 3)} for m, z in (("cd", zc), ("dbpk", zk))}
    return {"dbm": _f(dbm_list, 1), "snr": res, "scatter": scat, "spans": spans, "steps": steps}


def _ee_const(rng):
    from propagon.link.constellations import Constellation, awgn_bmd_rate, awgn_information
    cs = {"8psk": ("8-PSK", Constellation.psk(3)), "16qam": ("16-QAM", Constellation.qam(4)),
          "16apsk": ("16-APSK (4+12)", Constellation.apsk()), "64qam": ("64-QAM", Constellation.qam(6))}
    snr = np.arange(0.0, 24.01, 2.0)
    rows = []
    for k, (nm, c) in cs.items():
        rows.append({"id": k, "name": nm, "mi": _f(awgn_information(c, snr, order=12)), "bmd": _f(awgn_bmd_rate(c, snr, order=12)),
                     "x": _f(c.points.real, 4), "y": _f(c.points.imag, 4),
                     "labels": ["".join(map(str, r)) for r in c.labels]})
    return {"snr": _f(snr, 1), "cap": _f(np.log2(1 + 10 ** (snr / 10))), "rows": rows}


def e2e(what="pulse", kind="rrc", span=8, sps=8, beta=0.22, window="none", blocks=24, spans=10, steps=8, seed=1):
    """Link 3.4.  ``what``: ``"pulse"`` (a pulse, its spectrum, ACLR and eye), ``"discrete"`` (5G
    LDPC over BSC / Z / BEC with the capacity limits), ``"fibre"`` (16-QAM over spans of fibre:
    dispersion compensation against digital back-propagation), ``"const"`` (constellations on
    AWGN: mutual information and BMD rate)."""
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    out = {"version": L.__version__, "what": what}
    if what == "pulse":
        out.update(_ee_pulse(kind, int(span), int(sps), float(beta), window))
    elif what == "discrete":
        out.update(_ee_discrete(max(8, int(blocks)), rng))
    elif what == "fibre":
        out.update(_ee_fibre(max(1, int(spans)), [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0], max(1, int(steps)), rng))
    elif what == "const":
        out.update(_ee_const(rng))
    else:
        return {"error": f"unknown mode {what}"}
    out["ms"] = int(1000 * (time.time() - t0))
    return out


MC_NAMES = {"cp-ofdm": "CP-OFDM", "wola": "WOLA", "ufmc": "UFMC", "f-ofdm": "Filtered OFDM", "gfdm": "GFDM",
            "fbmc-hermite": "FBMC (Hermite)", "fbmc-phydyas": "FBMC (PHYDYAS)"}


def _mc_spectrum():
    from propagon.link import multicarrier as M
    rows = []
    for k, nm in MC_NAMES.items():
        w = M.multicarrier(k, 24, 14, 15e3, 128)
        f, p = M.spectrum(w, 8)
        keep = np.flatnonzero(f / 15e3 >= 6)
        g = M.guard_band(w) / 1e3
        rows.append({"id": k, "name": nm, "f": _f(f[keep][::2] / 15e3, 2), "psd": _f(np.maximum(p[keep][::2], -120), 1),
                     "eff": round(float(w.efficiency), 3), "burst": round(float(w.burst_efficiency), 3),
                     "leak": round(float(M.leakage(w, 1)), 1), "guard": None if not np.isfinite(g) else round(float(g))})
    return {"rows": rows}


def _mc_neighbour(scs2, power):
    from propagon.link import multicarrier as M
    g = np.array([0, 1, 2, 4, 8])
    m = int(scs2 // 15)
    rows = []
    for k, nm in MC_NAMES.items():
        o = M.multicarrier(k, 24 // m, 7, scs2 * 1e3, 128 // m, first=0)
        sir = []
        for d in g:
            v = M.multicarrier(k, 24, 7, 15e3, 128, first=-25 - int(d))
            sir.append(power + 10 * np.log10(np.mean(M.neighbour_interference(v, o, 37))))
        rows.append({"id": k, "name": nm, "i": _f(sir, 1)})
    return {"guard": _f(15 * g, 0), "rows": rows, "scs2": scs2, "power": power}


def _mc_coded(power, frames, seed):
    from propagon.link import multicarrier as M
    kinds = ("cp-ofdm", "ufmc", "f-ofdm", "fbmc-phydyas")
    wfs = {k: M.multicarrier(k, 24, 14, 15e3, 64, first=-24) for k in kinds}
    oth = {k: M.multicarrier(k, 24, 14, 15e3, 64, first=1) for k in kinds}

    def neighbour(w, rng):
        k = next(k for k, v in wfs.items() if v is w)
        return [(oth[k], int(rng.integers(64)), power)]

    snr = [8.0, 10.0, 12.0, 14.0, 18.0]
    r = M.run_multicarrier(wfs, None, snr, mcs=(6, 0.5), n_frames=frames, neighbour=neighbour, rng=seed)
    return {"snr": snr, "frames": frames, "power": power,
            "rows": [{"id": k, "name": MC_NAMES[k], "bler": _f(v.bler), "sinr": _f(v.sinr_db, 1), "tp": _f(v.throughput, 3)}
                     for k, v in r.items()]}


def _mc_spacing(fc_ghz, bw_ghz, speed, ds):
    from propagon.link import WideCarrier, numerology_tradeoff
    fc = fc_ghz * 1e9
    pn = [L.PhaseNoise.from_3gpp("38.803-ex2", fc, s) for s in ("bs", "ue")]
    scs = [15e3 * 2 ** k for k in range(10)]
    d = np.array([0, 1 / 3, 1]) * ds * 1e-9
    t = numerology_tradeoff(scs, bw_ghz * 1e9, speed / 3.6 * fc / 299792458.0, d, [1, 0.1, 0.01], pn, 25)
    rows = [{"scs": v.scs / 1e3, "pn": round(v.phase_noise_sir_db, 1), "delay": round(min(v.delay_sir_db, 60), 1),
             "doppler": round(min(v.doppler_sir_db, 60), 1), "se": round(v.efficiency, 2), "nfft": int(v.n_fft)} for v in t]
    best = max(rows, key=lambda q: q["se"])
    c = WideCarrier(bandwidth_mhz=bw_ghz * 1e3, scs_khz=best["scs"])
    return {"rows": rows, "best": best, "n_rb": int(c.n_rb)}


def filtered(what="spectrum", scs2=30, power=15, frames=4, fc_ghz=140, bw_ghz=2, speed=30, ds=60, seed=1):
    """Link 3.5 waveforms.  ``what``: ``"spectrum"``, ``"neighbour"`` (interference against the guard band),
    ``"coded"`` (LDPC-coded link beside an unsynchronised neighbour), ``"spacing"`` (numerology trade-off)."""
    t0 = time.time()
    if what == "spectrum":
        out = _mc_spectrum()
    elif what == "neighbour":
        out = _mc_neighbour(int(scs2), float(power))
    elif what == "coded":
        out = _mc_coded(float(power), max(1, int(frames)), int(seed))
    elif what == "spacing":
        out = _mc_spacing(float(fc_ghz), float(bw_ghz), float(speed), float(ds))
    else:
        return {"error": f"unknown mode {what}"}
    return {"version": L.__version__, "ms": int(1000 * (time.time() - t0)), **out}


def _ma_downlink(near, far, share):
    from propagon.link import noma
    a = np.linspace(0, 1, 101)
    rn, rf = noma.noma_rates(near, far, a)
    on, of = noma.oma_rates(near, far, a)
    pn, pf = noma.noma_rates(near, far, share)
    s = np.arange(0.0, 31.0, 1.0)
    bn, bf = noma.superposition_ber(s, s + far - near, share)
    x = float(np.interp(-float(pf), -of[::-1], on[::-1])) if of[0] > of[-1] else float(np.interp(float(pf), of, on))
    return {"noma": {"near": _f(rn), "far": _f(rf)}, "oma": {"near": _f(on), "far": _f(of)},
            "point": [round(float(pf), 2), round(float(pn), 2)], "oma_near": round(x, 2),
            "ber": {"snr": _f(s, 0), "near": _sig(bn), "far": _sig(bf)}, "share": share}


def _ma_uplink(case, users, sf, slots, seed):
    from propagon.link import noma
    c = noma.noma_cases()[case]
    users = users if users in c.n_users else c.n_users[0]
    ref = noma.company_results(case, users)
    snr = np.round(ref["median"] + np.array([-3.0, -1.5, 0.0, 1.5, 3.0]), 2)
    if c.tbs + 16 > 0.93 * 2 * 12 * 72 / sf:
        return {"error": f"{c.tbs} bits do not fit at spreading factor {sf}: choose a smaller one."}
    out = {}
    for rx in ("mmse-ic", "mmse"):
        r = noma.run_uplink_noma(users, c.tbs, snr, "none" if sf == 1 else "chirp", sf, receiver=rx, model=c.model,
                                 delay_spread=c.delay_spread, n_rx=c.n_rx, n_prb=c.n_prb, fc=c.fc, n_slots=slots, rng=seed)
        out[rx] = {"bler": _f(r.bler), "req": None if r.snr_at_10pct is None else round(r.snr_at_10pct, 2)}
    return {"case": case, "users": users, "sf": sf, "tbs": c.tbs, "slots": slots, "snr": _f(snr, 2), "rate": round(r.code_rate, 2),
            "ours": out, "curves": [[_f(s, 2), _sig(b)] for s, b in ref["curves"].values()],
            "ref": {k: round(ref[k], 2) for k in ("low", "median", "high")}}


def _ma_scma(channel, words, seed):
    from propagon.link import scma
    rows = []
    eb = np.array([2.0, 4.0, 6.0, 8.0, 10.0]) + (0 if channel == "awgn" else np.arange(5) * 1.5)
    for nm in ("huang-b", "huang-c"):
        cb = scma.scma_codebook(nm)
        r = scma.run_scma(cb, eb, channel, n_words=words, rng=seed)
        rows.append({"id": nm, "ber": _sig(r.ber)})
    y = sum(cb.codewords[j, i, 0] for j, i in enumerate(np.indices((4,) * 6).reshape(6, -1)))
    y = np.unique(np.round(y, 3))
    return {"eb": _f(eb, 1), "rows": rows, "words": words, "load": cb.load, "points": {"x": _f(y.real, 3), "y": _f(y.imag, 3)}}


def _ma_split(deg, snr, ant):
    from propagon.link import ratesplitting as R
    p = 10 ** (snr / 10)
    H = np.exp(-1j * np.outer([0, np.deg2rad(deg)], np.arange(ant)))
    reg = {}
    for s in ("rsma", "sdma", "noma"):
        v = R.rate_region(H, p, s, n_points=5, n_iter=80, starts=0)
        reg[s] = {"r1": _f(v[:, 0], 3), "r2": _f(v[:, 1], 3)}
    ang = [10, 20, 30, 45, 60]
    sw = {s: [] for s in ("rsma", "sdma", "noma", "cap")}
    com = []
    for d in ang:
        G = np.exp(-1j * np.outer([0, np.deg2rad(d)], np.arange(ant)))
        for s in ("rsma", "sdma", "noma"):
            q = R.optimize_precoders(G, p, s, n_iter=80, starts=0)
            sw[s].append(round(q.sum_rate, 2))
            if s == "rsma":
                com.append(round(q.common_power, 2))
        sw["cap"].append(round(float(R.dpc_sum_rate(G, p)), 2))
    return {"region": reg, "ang": ang, "sum": sw, "common": com, "single": round(float(np.log2(1 + p * ant)), 2)}


def access(what="uplink", near=20, far=0, share=0.8, case=2, users=6, sf=2, slots=12, channel="awgn", words=3000,
           deg=20, snr=20, ant=4, seed=1):
    """Link 3.5 multiple access.  ``what``: ``"downlink"`` (NOMA against splitting the band), ``"uplink"`` (TR 38.812
    cases against the companies), ``"scma"``, ``"split"`` (rate splitting, SDMA, NOMA with several antennas)."""
    t0 = time.time()
    if what == "downlink":
        out = _ma_downlink(float(near), float(far), min(0.99, max(0.51, float(share))))
    elif what == "uplink":
        out = _ma_uplink(int(case), int(users), int(sf), max(2, int(slots)), int(seed))
    elif what == "scma":
        out = _ma_scma(channel, max(500, int(words)), int(seed))
    elif what == "split":
        out = _ma_split(float(deg), float(snr), int(ant))
    else:
        return {"error": f"unknown mode {what}"}
    return {"version": L.__version__, "ms": int(1000 * (time.time() - t0)), **out}
