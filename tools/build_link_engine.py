"""Data for the Link 3.1 PyTorch-engine demo (link/#pt): needs propagon with Link >= 3.1 and PyTorch.

1. Same as NumPy: the largest difference between each engine block and its NumPy block on
   random inputs.
2. Batched simulator: the BLER of the NumPy simulator and of the engine on the same TDL-C slots,
   their run times, and the engine with fading drawn on the device against the batch size.
3. Training: a flooding normalised min-sum decoder (6 iterations) and the demapper's LLR scale
   trained end to end on TDL-C slots: loss and factors per step, BLER before and after.
4. Against Sionna: the results of the simulator repository's tools/compare_sionna_link.py
   (docs/link-sionna-compare.json), copied in.

    PYTHONPATH=../propagon python tools/build_link_engine.py [../propagon/docs/link-sionna-compare.json]

Writes link/engine.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch

import propagon.link as L
from propagon.cdl import TDL
from propagon.link import engine as E
from propagon.link import ldpc as NL
from propagon.link import polar as NP
from propagon.link.channel import channel_times

torch.set_num_threads(4)
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "link", "engine.json")
SIONNA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "propagon", "docs", "link-sionna-compare.json")
rng = np.random.default_rng(0)


def cn(*s):
    return (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / np.sqrt(2)


def rel(a, b):
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def equal_table():
    rows = []
    b = rng.integers(0, 2, 6 * 500)
    x = L.modulate(b, "64qam")
    y = x + 0.2 * cn(x.size)
    rows.append(["Mapping, 64QAM", rel(E.modulate(b, "64qam").numpy(), x), "symbols"])
    for m in ("exact", "maxlog"):
        rows.append([f"Demapping, 64QAM {m}", rel(E.demodulate(y, "64qam", 0.08, m).numpy(), L.demodulate(y, "64qam", 0.08, m)), "LLRs"])
    car = L.Carrier(n_rb=24, scs_khz=30)
    g = cn(2, car.n_sc, 28)
    xt = L.ofdm_modulate(g, car, window=8)
    rows.append(["OFDM modulation (WOLA)", rel(E.ofdm_modulate(g, car, window=8).numpy(), xt), "samples"])
    rows.append(["OFDM demodulation", rel(E.ofdm_demodulate(xt, car).numpy(), L.ofdm_demodulate(xt, car)), "grid"])
    yy, H = cn(500, 4), cn(500, 4, 2)
    for m in ("zf", "mmse", "ml", "kbest"):
        rows.append([f"Detection, {m.upper() if m != 'kbest' else 'K-best'}, 2 x 16QAM",
                     rel(E.detect(yy, H, 0.2, "16qam", m, k=16).numpy(), L.detect(yy, H, 0.2, "16qam", m, k=16)), "LLRs"])
    bits = rng.integers(0, 2, (8, 5000))
    rows.append(["CRC24A", float((E.crc_parity(bits, "24A").numpy() != L.crc_parity(bits, "24A")).sum()), "bits differ"])
    bg, Z = 1, 384
    gr = NL._graph(bg, Z)
    c = rng.integers(0, 2, (8, gr.K)).astype(np.int8)
    d = L.ldpc_encode(c, bg, Z)
    rows.append(["LDPC encoding, BG1 Z = 384", float((E.ldpc_encode(c, bg, Z).numpy() != d).sum()), "bits differ"])
    llr = (1 - 2.0 * d) * 1.3 + rng.standard_normal(d.shape) * 1.2
    for alg in ("bp", "nms"):
        a, t = L.ldpc_decode(llr, bg, Z, algorithm=alg), E.ldpc_decode(llr, bg, Z, algorithm=alg)
        rows.append([f"LDPC decoding, layered {alg.upper()}", rel(t.llr.numpy(), a.llr), "LLRs (iterations equal: "
                     + ("yes" if np.array_equal(a.iterations, t.iterations.numpy()) else "no") + ")"])
    A = L.transport_block_size(4, 0.5, n_re=6000)
    tb = rng.integers(0, 2, (4, A))
    cw = L.sch_encode(tb, 0.5, 24000, 4, rv=2)
    rows.append([f"DL-SCH encoding, {A} bits, rv 2", float((E.sch_encode(tb, 0.5, 24000, 4, rv=2).numpy() != cw).sum()), "bits differ"])
    ll = (1 - 2.0 * cw) * 1.5 + rng.standard_normal(cw.shape)
    ra, rb = L.sch_decode(ll, A, 0.5, 4, rv=2), E.sch_decode(ll, A, 0.5, 4, rv=2)
    rows.append(["DL-SCH decoding (HARQ buffer)", rel(rb.buffer.numpy(), ra.buffer), "soft buffer (blocks decoded alike: "
                 + ("yes" if np.array_equal(ra.tb_ok, rb.tb_ok.numpy()) else "no") + ")"])
    code = NP.polar_code(56, 200, i_il=True)
    cc = rng.integers(0, 2, (16, 56))
    f = NP.polar_rate_match(NP.polar_encode(cc, code), code)
    lp = NP.polar_rate_recover((1 - 2.0 * f) * 1.5 + rng.standard_normal(f.shape), code)
    ca, ma = NP.polar_decode(lp, code, 8)
    cb, mb = E.polar_decode(lp, code, 8)
    fin = np.isfinite(ma)
    rows.append(["Polar SCL, list 8", rel(mb.numpy()[fin], ma[fin]), "path metrics (paths equal: "
                 + ("yes" if np.array_equal(ca[fin], cb.numpy()[fin]) else "no") + ")"])
    return [{"block": r[0], "diff": r[1], "what": r[2]} for r in rows]


def simulator():
    car = L.Carrier(n_rb=24, scs_khz=30)

    def drop(r):
        return TDL.from_3gpp("C", 300e-9).channel(n_rx=2, max_doppler=50, times=channel_times(car, 1), rng=r)

    snr = [3, 4, 5, 6, 7, 8, 9]
    t = time.time()
    a = L.run_coded(car, 16, "qam64", snr, n_blocks=100, channel_factory=drop, rng=1)
    ta = time.time() - t
    t = time.time()
    b = E.run_coded(car, 16, "qam64", snr, n_blocks=100, channel_factory=drop, rng=1)
    tb = time.time() - t
    fad = E.TDLChannel("C", 300e-9, 50, n_rx=2)
    t = time.time()
    c = E.run_coded(car, 16, "qam64", snr, n_blocks=400, fading=fad, rng=2, batch=50)
    tc = time.time() - t
    scale = []
    for bs in (1, 4, 16, 64):
        n = max(16, bs * 2)
        t = time.time()
        E.run_coded(car, 16, "qam64", [6.0], n_blocks=n, fading=fad, rng=3, batch=bs)
        scale.append({"batch": bs, "slots_per_s": n / (time.time() - t)})
    t = time.time()
    L.run_coded(car, 16, "qam64", [6.0], n_blocks=32, channel_factory=drop, rng=3)
    np_rate = 32 / (time.time() - t)
    return {"snr": snr, "numpy": a.bler.tolist(), "engine": b.bler.tolist(), "device": c.bler.tolist(),
            "numpy_s": ta, "engine_s": tb, "device_s": tc, "blocks": 100, "device_blocks": 400,
            "equal": bool(np.array_equal(a.bler, b.bler)), "tbs": a.tbs, "scale": scale, "numpy_slots_per_s": np_rate}


def training():
    small = L.Carrier(n_rb=6, scs_khz=30)
    model = E.CodedLink(small, 14, fading=E.TDLChannel("C", 300e-9, 100, n_rx=2), max_iter=6, algorithm="nms",
                        alpha=1.0, schedule="flooding")
    snrs = [5.0, 6.0, 7.0, 8.0, 9.0]

    def bler():
        g = torch.Generator().manual_seed(123)
        with torch.no_grad():
            ok = torch.cat([model(100, torch.tensor(snrs), generator=g)["tb_ok"] for _ in range(6)], dim=1)
        return (1 - ok.double().mean(1)).tolist()

    before = bler()
    opt = torch.optim.Adam([model.alpha, model.llr_scale], lr=0.02)
    g = torch.Generator().manual_seed(0)
    hist = []
    t = time.time()
    for step in range(200):
        out = model(32, torch.tensor([6.0, 8.0]), generator=g)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        hist.append([step + 1, out["loss"].item(), model.alpha.item(), model.llr_scale.item()])
    secs = time.time() - t
    after = bler()
    # reference: exact BP with the same iterations, and the textbook factor 0.75
    ref = {}
    for name, alg, alpha in (("bp", "bp", 0.75), ("nms075", "nms", 0.75)):
        m2 = E.CodedLink(small, 14, fading=model.fading, max_iter=6, algorithm=alg, alpha=alpha, schedule="flooding",
                         trainable=False)
        gg = torch.Generator().manual_seed(123)
        with torch.no_grad():
            ok = torch.cat([m2(100, torch.tensor(snrs), generator=gg)["tb_ok"] for _ in range(6)], dim=1)
        ref[name] = (1 - ok.double().mean(1)).tolist()
    return {"snr": snrs, "before": before, "after": after, "bp": ref["bp"], "nms075": ref["nms075"],
            "history": hist, "seconds": secs, "blocks": 600, "tbs": model.tbs}


def main():
    out = {"version": L.__version__, "torch": torch.__version__, "machine": "laptop-class CPU, 4 threads, no GPU"}
    for name, fn in (("equal", equal_table), ("simulator", simulator), ("training", training)):
        t = time.time()
        out[name] = fn()
        print(name, f"{time.time() - t:.1f} s", flush=True)
    with open(SIONNA) as f:
        out["sionna"] = json.load(f)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
