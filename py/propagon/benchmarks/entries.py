"""Leaderboards: entries, their verification and the tables.

An entry is a small JSON document with the method, who made it, where its code is, its scores
and the SHA-256 checksum of its prediction files. :func:`entry` writes one from predictions,
:func:`verify` recomputes every score from the prediction files, and :func:`leaderboard` ranks
the entries that ship with Propagon (``data/leaderboard_v1.json``) plus any you pass in.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .core import EDITION, SCORED, check, load, score, task

_SKIP = ("primary", "n", "ci95")


def save_predictions(path, predictions: dict) -> str:
    """Write predictions as a compressed ``.npz`` (floats as float32, complex as complex64)."""
    out = {}
    for k, v in predictions.items():
        v = np.asarray(v)
        out[k] = v.astype(np.complex64) if np.iscomplexobj(v) else v.astype(np.float32) if v.dtype.kind == "f" else v
    path = str(path)
    path += "" if path.endswith(".npz") else ".npz"
    np.savez_compressed(path, **out)
    return path


def load_predictions(path) -> dict:
    """The arrays written by :func:`save_predictions`."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _digest(pred: dict) -> str:
    """SHA-256 over names, types, shapes and values (independent of the file's compression)."""
    h = hashlib.sha256()
    for k in sorted(pred):
        a = np.ascontiguousarray(pred[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _as_saved(pred):
    if not isinstance(pred, dict):
        return load_predictions(pred)
    return {k: (np.asarray(v).astype(np.complex64) if np.iscomplexobj(v) else np.asarray(v).astype(np.float32)
                if np.asarray(v).dtype.kind == "f" else np.asarray(v)) for k, v in pred.items()}


def _round(r):
    return {k: ([round(x, 4) for x in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v)
            for k, v in r.items()}


def entry(name: str, method: str, predictions: dict, title: str = "", by: str = "", code: str = "",
          training_data: str = "", notes: str = "", date: str | None = None) -> dict:
    """A leaderboard entry. ``predictions`` maps ``"test"`` and ``"shift"`` to predictions
    (``{array: values}`` or a file of :func:`save_predictions`); both are required. ``code`` is
    a link to the code that made them, ``training_data`` says what the method was trained on."""
    import datetime

    from .. import __version__
    t = task(name)
    missing = set(SCORED) - set(predictions)
    if missing:
        raise ValueError(f"predictions for {sorted(missing)} are missing")
    res, sha = {}, {}
    for sp in SCORED:
        p = _as_saved(predictions[sp])
        res[sp] = _round(score(name, p, sp))
        sha[sp] = _digest(p)
    return dict(edition=EDITION, task=t.name, method=method, title=title or method, by=by, code=code,
                training_data=training_data, notes=notes, date=date or datetime.date.today().isoformat(),
                propagon=__version__, results=res, predictions_sha256=sha)


def verify(ent: dict, predictions: dict, tol: float = 1e-3) -> list[str]:
    """Recompute an entry from its predictions; returns the problems found (empty: it holds)."""
    bad = []
    if ent.get("edition") != EDITION:
        bad.append(f"edition {ent.get('edition')!r} is not {EDITION}")
    for sp in SCORED:
        if sp not in predictions:
            bad.append(f"{sp}: no predictions")
            continue
        p = _as_saved(predictions[sp])
        if _digest(p) != ent["predictions_sha256"].get(sp):
            bad.append(f"{sp}: the predictions are not the ones of the entry (checksum)")
        try:
            check(ent["task"], p, len(load(ent["task"], sp)))
            now = score(ent["task"], p, sp)
        except ValueError as e:
            bad.append(f"{sp}: {e}")
            continue
        old = ent["results"][sp]
        for k in set(now) | set(old):
            a, b = now.get(k), old.get(k)
            if k == "primary" or a is None or b is None:
                if a != b:
                    bad.append(f"{sp}: {k} is {a}, the entry says {b}")
            elif not np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True):
                bad.append(f"{sp}: {k} is {a}, the entry says {b}")
    return bad


def _bundled() -> list[dict]:
    f = Path(__file__).parent / "data" / f"leaderboard_{EDITION}.json"
    return json.loads(f.read_text(encoding="utf-8"))["entries"] if f.exists() else []


def leaderboard(name: str, split: str = "test", extra=()) -> list[dict]:
    """The entries of a task ranked by its primary metric on ``split``. ``extra``: your own
    entries to rank with the published ones. Entries whose 95 % interval contains the score of the
    entry in first place are marked ``"ties_first"``."""
    t = task(name)
    if split not in SCORED:
        raise ValueError("split must be 'test' or 'shift'")
    rows = [e for e in [*_bundled(), *extra] if e["task"] == name]
    rows.sort(key=lambda e: e["results"][split][t.primary], reverse=t.higher)
    out = []
    for k, e in enumerate(rows):
        r = e["results"][split]
        lo, hi = r.get("ci95", [r[t.primary]] * 2)
        out.append(dict(rank=k + 1, method=e["method"], title=e["title"], by=e["by"], value=r[t.primary], ci95=[lo, hi],
                        ties_first=bool(k and lo <= rows[0]["results"][split][t.primary] <= hi),
                        metrics={m: v for m, v in r.items() if m not in _SKIP}, code=e.get("code", ""),
                        date=e.get("date", "")))
    return out


def format_table(name: str, split: str = "test", extra=()) -> str:
    """The leaderboard of a task as plain text."""
    t = task(name)
    rows = leaderboard(name, split, extra)
    w = max([len(r["title"]) for r in rows] + [6])
    out = [f"{t.title} ({t.name}, {split}): {t.primary} in {t.unit}, {'higher' if t.higher else 'lower'} is better"]
    out += [f"{r['rank']:3d}  {r['title']:{w}s}  {r['value']:8.3f}  [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
            for r in rows]
    return "\n".join(out)
