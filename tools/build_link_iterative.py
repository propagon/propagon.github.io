"""Data for the Link 3.3 iterative-receivers demo (link/#ir).

Copies in two result files of the simulator repository:

1. ``docs/link-iterative-compare.json`` from ``tools/compare_sionna_iterative.py`` (Sionna PHY
   against Propagon: EP, MMSE-PIC, ML with priors, interpolators, IDD error rates, run times);
2. ``docs/link-superimposed.json`` from ``tools/train_superimposed.py`` (learned superimposed
   pilots and neural receiver trained with the PyTorch engine, against classical receivers).

    python tools/build_link_iterative.py [../propagon]

Writes link/iterative.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    sim = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "propagon")
    out = {}
    for key, name in (("sionna", "link-iterative-compare.json"), ("superimposed", "link-superimposed.json")):
        p = os.path.join(sim, "docs", name)
        if os.path.exists(p):
            d = json.load(open(p))
            out[key] = d
        else:
            print("missing", p)
    with open(os.path.join(HERE, "link", "iterative.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote link/iterative.json", os.path.getsize(os.path.join(HERE, "link", "iterative.json")), "bytes")


if __name__ == "__main__":
    main()
