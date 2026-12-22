"""``propagon benchmark``: the benchmarks from the command line."""
from __future__ import annotations

import json
import sys


def add_parser(sub):
    """Add the ``benchmark`` command to the argparse sub-parsers ``sub``."""
    b = sub.add_parser("benchmark", help="benchmarks for AI channel models: data, scores, leaderboards")
    c = b.add_subparsers(dest="action", required=True)
    c.add_parser("list", help="the tasks and their metrics")
    p = c.add_parser("leaderboard", help="the ranked entries of one task or all")
    p.add_argument("task", nargs="?")
    p.add_argument("--split", default="test", choices=["test", "shift"])
    p = c.add_parser("download", help="download the data files of a task")
    p.add_argument("task")
    p.add_argument("--split", action="append", help="train, val, test or shift (default: all)")
    p = c.add_parser("run", help="run a reference method and save its predictions")
    p.add_argument("task")
    p.add_argument("method")
    p.add_argument("--split", default="test", choices=["test", "shift"])
    p.add_argument("--out", help="prediction file (default <task>_<method>_<split>.npz)")
    p = c.add_parser("score", help="score a prediction file (.npz)")
    p.add_argument("task")
    p.add_argument("predictions")
    p.add_argument("--split", default="test", choices=["val", "test", "shift"])
    p = c.add_parser("entry", help="write a leaderboard entry from two prediction files")
    p.add_argument("task")
    p.add_argument("method")
    p.add_argument("--test", required=True, help="prediction file of the test split")
    p.add_argument("--shift", required=True, help="prediction file of the shift split")
    for k in ("title", "by", "code", "training-data", "notes"):
        p.add_argument(f"--{k}", default="")
    p.add_argument("--out", help="entry file (default <task>_<method>.json)")
    p = c.add_parser("verify", help="recompute the scores of an entry from its prediction files")
    p.add_argument("entry")
    p.add_argument("--test", required=True)
    p.add_argument("--shift", required=True)


def run(a) -> int:
    """Run the parsed ``benchmark`` command; returns the exit code."""
    from . import (baselines, download, entry, format_table, load_predictions, run_baseline, save_predictions, score,
                   task, tasks, verify)
    try:
        if a.action == "list":
            for t in tasks():
                print(f"{t.name:16s} {t.title}: {t.primary} ({t.unit}, {'higher' if t.higher else 'lower'} is better)")
                print(f"{'':16s} methods: {', '.join(baselines(t.name))}")
        elif a.action == "leaderboard":
            print("\n\n".join(format_table(n, a.split) for n in ([a.task] if a.task else [t.name for t in tasks()])))
        elif a.action == "download":
            for sp in a.split or ("train", "val", "test", "shift"):
                print(download(a.task, sp))
        elif a.action == "run":
            pred = run_baseline(a.task, a.method, a.split)
            print("written to", save_predictions(a.out or f"{a.task}_{a.method}_{a.split}.npz", pred))
            print(json.dumps(score(a.task, pred, a.split), indent=1))
        elif a.action == "score":
            print(json.dumps(score(a.task, load_predictions(a.predictions), a.split), indent=1))
        elif a.action == "entry":
            task(a.task)
            e = entry(a.task, a.method, {"test": a.test, "shift": a.shift}, title=a.title, by=a.by, code=a.code,
                      training_data=a.training_data, notes=a.notes)
            out = a.out or f"{a.task}_{a.method}.json"
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(e, indent=1) + "\n")
            print("written to", out)
        elif a.action == "verify":
            with open(a.entry, encoding="utf-8") as f:
                bad = verify(json.load(f), {"test": a.test, "shift": a.shift})
            print("\n".join(bad) if bad else "the entry holds: every score was recomputed")
            return 1 if bad else 0
    except (KeyError, ValueError, OSError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
    return 0
