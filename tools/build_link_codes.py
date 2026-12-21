"""Data for the Link 3.2 codes demo (link/#fc): needs propagon with Link >= 3.2 and PyTorch.

1. Weighted BP: per-edge, per-iteration weights of a 10-iteration BP decoder for the BCH (63, 45)
   code, trained with the PyTorch engine (multi-loss BCE on all-zero codewords at 1 to 6 dB);
   the loss per step, and the block error rate of BP and weighted BP from 20,000 blocks per
   point.  The page runs the trained weights live in NumPy.
2. Against Sionna: the results of the simulator repository's tools/compare_sionna_codes.py
   (docs/link-codes-compare.json), copied in.

    PYTHONPATH=../propagon python tools/build_link_codes.py [../propagon/docs/link-codes-compare.json]

Writes link/codes.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch

import propagon.link as L
from propagon.link import bp, linear
from propagon.link import engine as E

torch.set_num_threads(4)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def weighted_bp(steps=1500, batch=120, iters=10):
    code = linear.bch_code(6, 3)
    torch.manual_seed(1)
    rs = np.random.default_rng(1)
    dec = E.BPDecoder(code.H, iters, trainable=True, per_iteration=True)
    opt = torch.optim.Adam(dec.parameters(), lr=0.01)
    zeros = torch.zeros(batch, code.n, dtype=torch.float64)
    loss_hist = []
    t = time.time()
    for _ in range(steps):
        eb = torch.tensor(rs.choice([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], batch))[:, None]
        sig2 = 1.0 / (2.0 * code.rate * 10 ** (eb / 10.0))
        y = 2.0 * (1.0 + torch.randn(batch, code.n, dtype=torch.float64) * sig2.sqrt()) / sig2
        loss = E.bp_multiloss(dec(y, keep_history=True).history, zeros)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_hist.append(loss.item())
    train_s = time.time() - t
    w = dec.weights.detach().numpy()
    rng = np.random.default_rng(7)
    grid = np.arange(1.0, 7.01, 1.0)
    a, b = [], []
    for eb in grid:
        x = linear.linear_encode(rng.integers(0, 2, (20000, code.k)), code)
        sig2 = 1.0 / (2.0 * code.rate * 10 ** (eb / 10.0))
        y = 2.0 * ((1.0 - 2.0 * x) + rng.normal(0, np.sqrt(sig2), x.shape)) / sig2
        a.append(float((bp.bp_decode(y, code.H, iters).bits != x).any(1).mean()))
        b.append(float((bp.bp_decode(y, code.H, iters, weights=w).bits != x).any(1).mean()))
        print(eb, a[-1], b[-1], flush=True)
    sm = np.convolve(loss_hist, np.ones(25) / 25, mode="valid")
    return {"weights": [[round(float(v), 4) for v in row] for row in w], "iters": iters, "edges": int(w.shape[1]),
            "steps": steps, "batch": batch, "train_s": round(train_s, 1),
            "loss_step": list(range(25, steps + 1, 10)), "loss": [round(float(v), 5) for v in sm[::10]],
            "ebno": grid.tolist(), "bler_bp": a, "bler_wbp": b, "blocks": 20000}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "propagon", "docs", "link-codes-compare.json")
    out = {"version": L.__version__, "torch": torch.__version__}
    with open(src) as f:
        out["sionna"] = json.load(f)
    out["wbp"] = weighted_bp()
    with open(os.path.join(HERE, "link", "codes.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote link/codes.json")


if __name__ == "__main__":
    main()
