"""Benchmarks for AI channel models: frozen data, fixed splits, one scoring rule, leaderboards.

>>> from propagon import benchmarks as bench
>>> bench.tasks()                                   # the eight tasks
>>> train = bench.load("beam-spatial", "train")     # downloaded once, checked by SHA-256
>>> test = bench.load("beam-spatial", "test")
>>> pred = {"scores": my_model(test.inputs["rsrp_b"])}
>>> bench.score("beam-spatial", pred)               # metrics with a 95 % interval
>>> bench.leaderboard("beam-spatial")

* :mod:`propagon.benchmarks.core`: the tasks, the data files, the metrics and :func:`score`.
* :mod:`propagon.benchmarks.reference`: reference methods for every task.
* :mod:`propagon.benchmarks.entries`: entries, their verification and the tables.

Every task has a ``test`` split (same distribution as the training data, other deployments,
cities or places) and a ``shift`` split (another scenario, speed, continent, hall, carrier or
season), so a leaderboard shows both accuracy and how well a method carries over.
"""
from .reference import baselines, run_baseline  # noqa: F401
from .entries import (  # noqa: F401
    entry,
    format_table,
    leaderboard,
    load_predictions,
    save_predictions,
    verify,
)
from .core import (  # noqa: F401
    EDITION,
    PAYLOADS,
    TASKS,
    Split,
    Task,
    data_dir,
    download,
    evaluate_codec,
    load,
    material_scene,
    score,
    task,
    tasks,
)
