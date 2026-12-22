"""Writer for MATLAB version 7.3 MAT-files (3.3).

A 7.3 file is an HDF5 file with a 512-byte MATLAB header; it has no 2 GB limit.
Written: numbers (also complex), logicals, text, and dicts as structs. Needs h5py.
"""
from __future__ import annotations

import datetime
import os

import numpy as np

from .base import need

_CLASS = {"f8": "double", "f4": "single", "i1": "int8", "i2": "int16", "i4": "int32", "i8": "int64", "u1": "uint8",
          "u2": "uint16", "u4": "uint32", "u8": "uint64"}


def _put(h5py, group, name, value, compress):
    if not name.isidentifier() or name.startswith("_") or len(name) > 63:
        raise ValueError(f"{name!r} is not a valid MATLAB name")
    if isinstance(value, dict):
        g = group.create_group(name)
        g.attrs["MATLAB_class"] = np.bytes_("struct")
        for k, v in value.items():
            _put(h5py, g, k, v, compress)
        return
    attrs = {}
    if isinstance(value, str):
        x = np.frombuffer(value.encode("utf-16-le"), np.uint16)[None]
        attrs = dict(MATLAB_class=np.bytes_("char"), MATLAB_int_decode=np.int32(2))
    else:
        x = np.atleast_2d(np.asarray(value))              # a vector becomes a row
        if x.dtype == bool:
            x = x.astype(np.uint8)
            attrs = dict(MATLAB_class=np.bytes_("logical"), MATLAB_int_decode=np.int32(1))
        elif x.dtype.kind == "c":
            part = np.dtype("f4") if x.dtype == np.complex64 else np.dtype("f8")
            attrs = dict(MATLAB_class=np.bytes_(_CLASS[part.str[1:]]))
            z = np.empty(x.shape, np.dtype([("real", part), ("imag", part)]))
            z["real"], z["imag"] = x.real, x.imag
            x = z
        elif x.dtype.str[1:] in _CLASS:
            attrs = dict(MATLAB_class=np.bytes_(_CLASS[x.dtype.str[1:]]))
        else:
            raise TypeError(f"cannot write {x.dtype} ({name}) to a MAT-file")
    if x.size == 0:                                       # MATLAB stores the size of an empty array instead
        d = group.create_dataset(name, data=np.array(x.shape, np.uint64))
        attrs["MATLAB_empty"] = np.uint8(1)
    else:
        kw = dict(compression="gzip", compression_opts=4, shuffle=True) if compress and x.size > 1000 else {}
        d = group.create_dataset(name, data=x.T, **kw)   # MATLAB's first dimension is the fastest
    for k, v in attrs.items():
        d.attrs[k] = v


def save_mat73(filename, variables: dict, compress: bool = True) -> str:
    """Write ``variables`` (name to array, number, text, bool or dict) to a
    version 7.3 MAT-file. One-dimensional arrays become row vectors."""
    h5py = need("h5py")
    filename = os.fspath(filename)
    with h5py.File(filename, "w", userblock_size=512) as f:
        for k, v in variables.items():
            _put(h5py, f, k, v, compress)
    stamp = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")
    head = f"MATLAB 7.3 MAT-file, Platform: Propagon, Created on: {stamp} HDF5 schema 1.00 ."
    with open(filename, "r+b") as f:
        f.write(head.encode("ascii").ljust(116)[:116] + b"\0" * 8 + b"\x00\x02IM")
    return filename
