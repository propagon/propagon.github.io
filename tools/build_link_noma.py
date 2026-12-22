"""Data for the Link 3.5 multiple-access demo (link/#ma).

1. ``docs/link-noma-compare.json`` of the simulator repository (``tools/compare_38812_noma.py``: uplink NOMA
   against the 3GPP companies' results in TR 38.812);
2. the minimum distances and union bounds of the SCMA codebooks at the demo's Eb/N0 values.

    PYTHONPATH=../propagon python tools/build_link_noma.py [../propagon]

Writes link/noma.json.
"""
import json
import os
import sys

import numpy as np

from propagon.link import scma

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EB = [2.0, 4.0, 6.0, 8.0, 10.0]          # as in py/link_demos.py, _ma_scma on noise only


def main():
    sim = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "propagon")
    with open(os.path.join(sim, "docs", "link-noma-compare.json")) as f:
        out = json.load(f)
    out["scma"] = {}
    for name in ("huang-b", "huang-c"):
        cb = scma.scma_codebook(name)
        out["scma"][name] = {"dmin": round(float(cb.min_distance()), 2),
                             "bound": [float(f"{v:.3g}") for v in np.asarray(cb.ber_bound(EB))]}
    dst = os.path.join(HERE, "link", "noma.json")
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", os.path.relpath(dst, HERE), os.path.getsize(dst), "bytes")


if __name__ == "__main__":
    main()
