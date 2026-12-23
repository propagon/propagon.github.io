"""``propagon imt2030``: IMT-2030 evaluations from the command line."""
from __future__ import annotations

import sys
from pathlib import Path


def add_parser(sub):
    """Add the ``imt2030`` command to the argparse sub-parsers ``sub``."""
    b = sub.add_parser("imt2030", help="evaluate a radio technology with the ITU-R IMT-2030 methods")
    c = b.add_subparsers(dest="action", required=True)
    c.add_parser("documents", help="which standards documents are published and used")
    p = c.add_parser("requirements", help="the requirements of Report ITU-R M.2576")
    p.add_argument("--environment")
    p = c.add_parser("candidate", help="write a candidate file (JSON) to start from")
    p.add_argument("--out", default="candidate.json")
    p = c.add_parser("run", help="run an evaluation and save it")
    p.add_argument("--candidate", help="candidate file (JSON or TOML; default: 5G NR as the reference)")
    p.add_argument("--plan", default="quick", choices=["calculated", "quick", "full"])
    p.add_argument("--evaluator", default="")
    p.add_argument("--workers", type=int, default=1, help="simulations at the same time (up to 11 GB of memory each)")
    p.add_argument("--resume", action="store_true", help="continue the evaluation in --out: run only what it does not have yet")
    p.add_argument("--out", default="evaluation.json")
    p = c.add_parser("report", help="write the report of a saved evaluation")
    p.add_argument("evaluation")
    p.add_argument("--out", default="evaluation.html", help=".html or .md")
    p.add_argument("--link-budgets", action="store_true")
    p = c.add_parser("fill", help="fill your copy of the Word file of Report ITU-R M.2578")
    p.add_argument("evaluation")
    p.add_argument("template")
    p.add_argument("--out", default="M.2578_filled.docx")
    p = c.add_parser("verify", help="repeat the runs of a saved evaluation and compare")
    p.add_argument("evaluation")
    p.add_argument("--only", action="append", help="function to repeat (repeatable; default: all)")


def _progress(i, n, step, seconds):
    args = ", ".join(f"{k}={v}" for k, v in (step.get("args") or {}).items())
    print(f"[{i}/{n}] {step['function']}({args}) {seconds:.0f} s", flush=True)


def run(a) -> int:
    """Run the parsed ``imt2030`` command; returns the exit code."""
    from . import Candidate, Evaluation, documents, fill_template, nr_reference, report, requirements
    from .report import format_required
    try:
        if a.action == "documents":
            for d in documents():
                print(f"{d['document']:36s} {d['status']:10s} {d['used']}")
        elif a.action == "requirements":
            for r in requirements(environment=a.environment):
                print(f"{r['id']:38s} {format_required(r):>22s} {r['unit'] or '':18s} {r['method']}")
        elif a.action == "candidate":
            print("written to", nr_reference().save(a.out))
        elif a.action == "run":
            ev = Evaluation(Candidate.load(a.candidate) if a.candidate else None, evaluator=a.evaluator)
            if a.resume and Path(a.out).exists():
                old = Evaluation.load(a.out)
                ev.evaluator = a.evaluator or old.evaluator
                ev.merge(old)

            def progress(*x):
                ev.save(a.out)                                       # keep what is finished
                _progress(*x)
            ev.run(a.plan, progress=progress, workers=a.workers, resume=a.resume)
            print(ev.table())
            print("written to", a.out)
        elif a.action == "report":
            report(Evaluation.load(a.evaluation), a.out, link_budgets=a.link_budgets)
            print("written to", a.out)
        elif a.action == "fill":
            n = fill_template(Evaluation.load(a.evaluation), a.template, a.out)
            print(f"{n['results']} results and {n['link_budget']} link budget cells written to {a.out}")
        elif a.action == "verify":
            rows = Evaluation.load(a.evaluation).verify(a.only, progress=_progress)
            for r in rows:
                print(f"{r['requirement']:38s} {'same' if r['same'] else 'DIFFERENT'}  {r['recorded']} | {r['repeated']}")
            return 0 if rows and all(r["same"] for r in rows) else 1
    except (ValueError, OSError, ImportError) as e:
        print("error:", e, file=sys.stderr)
        return 2
    return 0
