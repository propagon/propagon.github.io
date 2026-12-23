"""C code of this package, compiled on the machine that runs it.

Propagon stays a pure Python package: the C sources lie in ``csrc`` and are
compiled the first time they are needed, when the machine has a C compiler
(``cc``, ``gcc`` or ``clang``, or the one named in the environment variable
``CC``). The result is kept in the cache folder of the user. Without a
compiler everything still works, with NumPy. ``PROPAGON_NATIVE=0`` turns the
C code off.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

__all__ = ["compiler", "load", "source"]

_FLAGS = ("-O3", "-ffast-math", "-fPIC", "-shared", "-std=c99", "-pthread")


def source(name: str) -> Path:
    """The path of a C source or header of this package."""
    return Path(__file__).with_name("csrc") / name


def compiler() -> str | None:
    """The C compiler of this machine, or None."""
    if os.environ.get("PROPAGON_NATIVE", "1") == "0" or sys.platform in ("win32", "emscripten"):
        return None
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base) / "propagon"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "propagon"
    return Path.home() / ".cache" / "propagon"


def _cpu() -> str:
    """Code for one processor must not be found by another one that shares
    the folder."""
    try:
        with open("/proc/cpuinfo") as f:
            return next((line for line in f if line.startswith(("flags", "Features"))), "")
    except OSError:
        return platform.processor()


def build(sources, folder=None, flags=()) -> Path:
    """Compile C ``sources`` into a shared library and give its path. Raises
    ``RuntimeError`` with the words of the compiler when that fails."""
    cc = compiler()
    if cc is None:
        raise RuntimeError("no C compiler found")
    sources = [Path(s) for s in sources]
    key = hashlib.sha256()
    for part in (cc, platform.machine(), _cpu(), *_FLAGS, *flags):
        key.update(part.encode())
    for s in sources:
        key.update(s.read_bytes())
    folder = _cache() if folder is None else Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{sources[0].stem}-{key.hexdigest()[:16]}.so"
    if out.exists():
        return out
    error = ""
    for native in (("-march=native",), ()):                          # some compilers do not know it
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=folder)          # two programs may do this at once
        os.close(fd)
        r = subprocess.run([cc, *_FLAGS, *native, *flags, "-o", tmp, *map(str, sources), "-lm"],
                           capture_output=True, text=True, check=False)
        if r.returncode == 0:
            os.replace(tmp, out)
            return out
        os.unlink(tmp)
        error = r.stderr
    raise RuntimeError(f"{cc} could not compile {sources[0].name}:\n{error}")


@lru_cache(None)
def load(name: str):
    """The library of ``csrc/<name>.c``, or None when it cannot be made."""
    if compiler() is None:
        return None
    try:
        return ctypes.CDLL(str(build([source(name + ".c")])))
    except (OSError, RuntimeError):
        try:                                                          # no folder for the user
            return ctypes.CDLL(str(build([source(name + ".c")], tempfile.mkdtemp(prefix="propagon-"))))
        except (OSError, RuntimeError):
            return None
