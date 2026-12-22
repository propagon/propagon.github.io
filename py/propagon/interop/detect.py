"""Open the results of any supported ray tracer without naming it (4.0)."""
from __future__ import annotations

import os
from pathlib import Path


def detect(source) -> str:
    """Whose results ``source`` holds: ``"insite"``, ``"aodt"``, ``"matlab"``, ``"sionna"`` or
    ``"propagon"`` (a scenario file). See :func:`load` for what it can be."""
    if isinstance(source, dict):
        for tool, key in (("aodt", "raypaths"), ("matlab", "coordinates"), ("sionna", "jones_tx")):
            if key in source:
                return tool
    elif isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(p)
        if p.is_dir():
            if (p / "raypaths.parquet").exists() or (p / "raypaths").is_dir():
                return "aodt"
            if any(p.rglob("*.p2m")):
                return "insite"
        tool = {".pgs": "propagon", ".npz": "sionna", ".mat": "matlab", ".p2m": "insite", ".parquet": "aodt"}.get(p.suffix.lower())
        if tool and p.is_file():
            return tool
    elif type(source).__module__.split(".")[0] in ("sionna", "sionna_rt"):
        return "sionna"
    raise ValueError(f"cannot tell which ray tracer made {source if isinstance(source, (str, os.PathLike)) else type(source).__name__}: "
                     "use load_insite, load_aodt, load_matlab or load_sionna")


def load(source, **kw):
    """Results of any of these ray tracers as a scenario; :func:`detect` finds out whose they are.

    ``source``: a Wireless InSite project folder (or one of its ``.p2m`` files), a folder of AODT
    Parquet tables (or one of the files), a MAT-file of ``propagon_export_rays``, a file of
    :func:`save_sionna`, a live Sionna ``Paths`` object, a Propagon ``.pgs`` file, or the
    arrays or tables that ``load_sionna``, ``load_aodt`` and ``load_matlab`` take. Keywords go to
    the ``load_*`` function of the tool, for example ``scene``."""
    tool = detect(source)
    if tool == "propagon":
        from ..atlas import load as load_scenario
        return load_scenario(source, **kw)
    from . import load_aodt, load_insite, load_matlab, load_sionna
    if tool in ("insite", "aodt") and not isinstance(source, dict) and Path(source).is_file():
        source = Path(source).parent
    return dict(insite=load_insite, aodt=load_aodt, matlab=load_matlab, sionna=load_sionna)[tool](source, **kw)
