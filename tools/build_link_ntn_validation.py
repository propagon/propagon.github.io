"""Build link/ntn_validation.json, the Propagon Link satellite report shown at /link/#nt.

The input is the simulator's report (docs/link-ntn-validation.json in propagon/propagon, written by
``examples/link/14_ntn.py --full --out docs/link-ntn-validation.json``). The page keeps what the
chart and tables need: one row per TS 38.108 requirement (required and simulated SNR, margin,
throughput and residual BLER curves), the terrestrial TS 38.104 cross-check, and the satellite
physics (pre-compensation along a pass, a residual offset against DM-RS bundling, HARQ round trips).

    python tools/build_link_ntn_validation.py ../propagon/docs/link-ntn-validation.json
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
    rows, count = [], {}
    for x in sorted(d["results"], key=lambda x: x["index"]):
        q, r = x["requirement"], x["result"]
        i = count.get(q["table"], 0)
        count[q["table"]] = i + 1
        rows.append({"table": q["table"], "index": i, "kind": q["kind"], "n_tx": q["n_tx"], "n_rx": q["n_rx"],
                     "channel": q["channel"], "frc": q["frc"], "mod": q["modulation"], "rate": q["code_rate_1024"],
                     "n_rb": q["n_rb"], "tbs": q["tbs"], "fraction": q["fraction"], "target_bler": q["target_bler"],
                     "aggregation": q["aggregation"], "mapping": q["mapping"], "bw": q["bandwidth_mhz"],
                     "scs": q["scs_khz"], "req": q["snr_db"], "sim": _num(x["simulated_snr_db"]),
                     "margin": _num(x["margin_db"]), "at_req": _num(x["throughput_at_requirement"], 4),
                     "passed": x["passed"], "metric": x["metric"], "n_tb": r["n_tb"],
                     "snr": [_num(v) for v in r["snr_db"]], "tput": [_num(v, 4) for v in r["throughput"]],
                     "resid": [_num(v, 4) for v in r["residual_bler"]]})
    terr = []
    for t in d["terrestrial"]:
        r = t["result"]
        terr.append({"table": t["table"], "frc": t["frc"], "channel": t["channel"], "aggregation": t["aggregation"],
                     "bundling": t["bundling"], "req": t["snr_db"], "sim": _num(t["simulated_snr_db"]),
                     "margin": _num(t["margin_db"]), "target": "1 % residual BLER" if t.get("target_bler") else
                     f"{t.get('fraction', 70)} % throughput", "n_tb": r["n_tb"],
                     "snr": [_num(v) for v in r["snr_db"]], "tput": [_num(v, 4) for v in r["throughput"]],
                     "resid": [_num(v, 4) for v in r["residual_bler"]]})
    ph = d["physics"]
    b = ph["bundling"]
    phys = {"pass": {"altitude_km": ph["pass"]["altitude_m"] / 1e3, "fc": ph["pass"]["fc"],
                     "rows": [{k: (_num(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                              for r in ph["pass"]["rows"]]},
            "bundling": {"snr": b["snr_db"], "n_tb": b.get("n_tb"), "frc": b.get("frc"), "channel": b.get("channel"),
                         "rows": [{"case": r["case"], "snr70": _num(r["snr70_db"]),
                                   "tput": [_num(v, 4) for v in r["throughput"]]} for r in b["rows"]]},
            "harq": [{"altitude_km": h["altitude_m"] / 1e3, "payload": h["payload"], "rtt_ms": _num(h["rtt_s"] * 1e3),
                      "need": h["processes_needed"], "s16": _num(h["share"]["16"], 3), "s32": _num(h["share"]["32"], 3)}
                     for h in ph["harq"]]}
    f = d["frcs"]
    out = {"source": "propagon/docs/link-ntn-validation.json (examples/link/14_ntn.py --full)",
           "spec": d["spec"], "link_version": d["link_version"], "n_tb": d["n_tb"], "receiver": d["receiver"],
           "harq": d["harq"], "frcs": {"total": f["total"], "reproduced": f["total"] - len(f["differ"]), "differ": f["differ"]},
           "results": rows, "terrestrial": terr, "physics": phys}
    dst = ROOT / "link" / "ntn_validation.json"
    dst.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    met = sum(x["passed"] for x in rows)
    print(f"{dst.relative_to(ROOT)}: {len(rows)} requirements, {met} met, {out['frcs']['reproduced']} of "
          f"{f['total']} FRCs reproduced, {len(terr)} terrestrial checks, {dst.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent / "propagon" / "docs" / "link-ntn-validation.json"))
