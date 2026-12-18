"""Build link/validation.json, the Propagon Link validation report shown at /link/#val.

The input is the simulator's report (docs/link-validation.json in propagon/propagon, written by
``examples/link/05_validation.py --full --out docs/link-validation.json``). The page keeps
what the chart and table need: one row per TS 38.104 requirement with the required and
simulated SNR, the margin and the throughput curve.

    python tools/build_link_validation.py ../propagon/docs/link-validation.json
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _num(v, nd=2):
    return None if v is None or not math.isfinite(v) else round(float(v), nd)


def main(src: str) -> None:
    d = json.loads(Path(src).read_text())
    rows = []
    for x in d["results"]:
        q, r = x["requirement"], x["result"]
        rows.append({"table": q["table"], "index": x["index"], "n_tx": q["n_tx"], "n_rx": q["n_rx"],
                     "channel": q["channel"], "frc": q["frc"], "mod": q["modulation"],
                     "rate": q["code_rate_1024"], "tbs": q["tbs"], "fraction": q["fraction"],
                     "mapping": q["mapping"], "bw": q["bandwidth_mhz"], "scs": q["scs_khz"],
                     "req": q["snr_db"], "sim": _num(x["simulated_snr_db"]), "margin": _num(x["margin_db"]),
                     "at_req": _num(x["throughput_at_requirement"], 4), "passed": x["passed"],
                     "snr": [_num(v) for v in r["snr_db"]], "tput": [_num(v, 4) for v in r["throughput"]]})
    f = d["frcs"]
    out = {"source": "propagon/docs/link-validation.json (examples/link/05_validation.py --full)",
           "spec": d["spec"], "link_version": d["link_version"], "n_tb": d["n_tb"], "tables": d["tables"],
           "receiver": d["receiver"], "harq": d["harq"],
           "frcs": {"total": f["total"], "reproduced": f["total"] - len(f["differ"]), "differ": f["differ"]},
           "results": rows}
    dst = ROOT / "link" / "validation.json"
    dst.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    met = sum(x["passed"] for x in rows)
    print(f"{dst.relative_to(ROOT)}: {len(rows)} requirements, {met} met, {out['frcs']['reproduced']} of "
          f"{f['total']} FRCs reproduced, {dst.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent / "propagon" / "docs" / "link-validation.json"))
