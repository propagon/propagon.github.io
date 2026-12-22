"""ITU-R digital products used by the models: world maps of refractivity
(Rec. ITU-R P.453, shipped with P.1812-8) and the tabulated field-strength
curves of Rec. ITU-R P.1546-6.

ITU-R does not allow these files to be redistributed, so Propagon does not
contain them. They are downloaded from itu.int on first use into
``~/.cache/propagon/itu`` (or ``$PROPAGON_ITU_DATA``); you can also put the
files there yourself."""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = ["data_dir", "refractivity", "field_strength_tables"]

URLS = {
    "R-REC-P.1812-8-202509.zip":
        "https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.1812-8-202509-I%21%21ZIP-E.zip",
    "P1546-tabulated-field-strength.xls":
        "https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/Software%20Products/"
        "Tabulated%20field%20strength%20values.xls",
}


def data_dir() -> Path:
    """Folder that holds the downloaded ITU-R files."""
    return Path(os.environ.get("PROPAGON_ITU_DATA") or Path.home() / ".cache" / "propagon" / "itu")


def _file(name: str) -> Path:
    path = data_dir() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(URLS[name], timeout=120) as r:
                blob = r.read()
        except OSError as e:
            raise RuntimeError(f"could not download {URLS[name]} ({e}); save it as {path}") from e
        tmp = path.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(path)
    return path


@lru_cache(maxsize=1)
def _maps():
    out = {}
    with zipfile.ZipFile(_file("R-REC-P.1812-8-202509.zip")) as z:
        for n in ("DN50", "N050", "LAT", "LON"):
            out[n] = np.loadtxt(io.BytesIO(z.read(f"{n}.TXT")))
    return out


def refractivity(lat: float, lon: float):
    """Median refractivity lapse rate ``delta_n`` [N-units/km] and sea-level
    surface refractivity ``n0`` [N-units] at a place, from the ITU-R world maps
    (1.5 deg grid, bilinear interpolation). Use them in :func:`propagon.itu.p1812`
    and :func:`propagon.itu.p452`."""
    m = _maps()
    y, x = (90.0 - lat) / 1.5, (lon % 360.0) / 1.5
    i, j = min(int(y), 119), min(int(x), 239)
    u, v = y - i, x - j
    return tuple(float((1 - u) * ((1 - v) * g[i, j] + v * g[i, j + 1]) + u * ((1 - v) * g[i + 1, j] + v * g[i + 1, j + 1]))
                 for g in (m["DN50"], m["N050"]))


@lru_cache(maxsize=1)
def field_strength_tables() -> dict:
    """Curves of P.1546-6, Figs. 1 to 24: ``{(path, MHz, percent): array}`` of
    shape (78 distances, 8 heights), plus ``"distance"`` [km] and
    ``"height"`` [m]. Reading the ITU spreadsheet needs ``xlrd``
    (``pip install "propagon[itu]"``); the numbers are then kept as ``.npz``."""
    cache = data_dir() / "p1546_tables.npz"
    if cache.exists():
        with np.load(cache) as z:
            raw = {k: z[k] for k in z.files}
    else:
        try:
            import xlrd
        except ImportError as e:
            raise ImportError('reading the P.1546 tables needs xlrd: pip install "propagon[itu]"') from e
        raw = {}
        for s in xlrd.open_workbook(str(_file("P1546-tabulated-field-strength.xls"))).sheets():
            f = {"100 MHz": 100, "600 MHz": 600, "2 GHz": 2000}[str(s.cell_value(1, 1)).strip()]
            t, kind = int(s.cell_value(2, 1)), str(s.cell_value(3, 1)).strip().lower()
            n = int(s.cell_value(5, 1))
            raw["height"] = np.array([s.cell_value(5, c) for c in range(2, 10)], float)
            raw["distance"] = np.array([s.cell_value(6 + r, 1) for r in range(n)], float)
            tab = np.array([[s.cell_value(6 + r, c) for c in range(2, 10)] for r in range(n)], float)
            for k in (("cold sea", "warm sea") if kind == "sea" else (kind,)):
                raw[f"{k}|{f}|{t}"] = tab
        np.savez(cache, **raw)
    out = {}
    for k, v in raw.items():
        p = k.split("|")
        out[(p[0], int(p[1]), int(p[2])) if len(p) == 3 else k] = v
    return out
