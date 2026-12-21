"""Data for the Link 3.4 demo (link/#ee).

Copies in two result files of the simulator repository:

1. ``docs/link-e2e-compare.json`` from ``tools/compare_sionna_e2e.py`` (Sionna PHY against
   Propagon: pulses, resampling, spectra, discrete channels, fibre, constellations);
2. ``docs/link-e2e.json`` from ``tools/train_e2e.py`` (learned constellations and learned
   digital back-propagation, trained with the PyTorch engine).

    python tools/build_link_e2e.py [../propagon]

Writes link/e2e.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    sim = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "propagon")
    out = {}
    for key, name in (("sionna", "link-e2e-compare.json"), ("train", "link-e2e.json")):
        p = os.path.join(sim, "docs", name)
        if os.path.exists(p):
            out[key] = json.load(open(p))
        else:
            print("missing", p)
    dst = os.path.join(HERE, "link", "e2e.json")
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", os.path.relpath(dst, HERE), os.path.getsize(dst), "bytes")


if __name__ == "__main__":
    main()
