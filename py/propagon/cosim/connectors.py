"""The parts of Propagon that go into other simulators.

They are source code of Propagon, not of ns-3 or OMNeT++, under the MIT
licence, so they may be combined with either.
"""
from __future__ import annotations

import shutil
from pathlib import Path

__all__ = ["write_cpp_client", "write_ns3_module", "write_omnetpp_project"]

_HERE = Path(__file__).parent


def _copy(source: Path, to: Path) -> list:
    out = []
    for f in sorted(source.rglob("*")):
        if f.is_file():
            at = to / f.relative_to(source)
            at.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, at)
            out.append(at)
    return out


def write_cpp_client(folder) -> Path:
    """Write ``propagon-client.h`` into ``folder``, the client for simulators
    of your own in C++17, with a small simulator that uses it
    (``example.cc``). It needs POSIX sockets."""
    to = Path(folder) / "propagon"
    _copy(_HERE / "cpp", to)
    return to


def write_ns3_module(ns3) -> Path:
    """Write the module ``propagon`` into ``contrib`` of the ns-3 folder
    ``ns3`` (tested with ns-3.49). Then configure and build ns-3 as usual::

        ./ns3 configure --enable-examples --enable-modules "propagon;applications;point-to-point"
        ./ns3 build

    Its models are ``ns3::PropagonPropagationLossModel``,
    ``ns3::PropagonPropagationDelayModel``,
    ``ns3::PropagonSpectrumPropagationLossModel``, ``ns3::PropagonChannelModel``
    and ``ns3::PropagonNetwork``, with ``ns3::PropagonHelper``. Returns the
    folder of the module."""
    ns3 = Path(ns3)
    if not (ns3 / "contrib").is_dir() or not (ns3 / "src" / "core").is_dir():
        raise ValueError(f"{ns3} is not the folder of ns-3: it needs src and contrib")
    to = ns3 / "contrib" / "propagon"
    _copy(_HERE / "ns3", to)
    shutil.copyfile(_HERE / "cpp" / "propagon-client.h", to / "model" / "propagon-client.h")
    shutil.copyfile(_HERE / "cpp" / "LICENSE", to / "LICENSE")
    return to


def write_omnetpp_project(folder) -> Path:
    """Write the OMNeT++ project ``propagon`` into ``folder`` (tested with
    OMNeT++ 6.5 and INET 4.8)."""
    to = Path(folder) / "propagon"
    _copy(_HERE / "omnetpp", to)
    (to / "run").chmod(0o755)
    shutil.copyfile(_HERE / "cpp" / "propagon-client.h", to / "src" / "propagon-client.h")
    shutil.copyfile(_HERE / "cpp" / "LICENSE", to / "LICENSE")
    return to
