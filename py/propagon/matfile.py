"""MATLAB ``.mat`` files in pure NumPy: channels for MATLAB and Octave, read
completely or in part.

:func:`savemat` and :func:`loadmat` write and read the documented MAT-file
Level 5 format (``save -v7`` and ``-v6`` in MATLAB): numeric and logical
arrays, text, cell arrays and structs. :func:`save_channels` stores one or many
:class:`~propagon.simulation.Channel` objects, and :func:`load_channels` reads
back all of them or only some links, antennas, snapshots or parameters. The
file is mapped into memory, so a partial read touches only the bytes it needs.

Each link is a struct ``ch_<row>_<column>`` (row: receiver, column:
transmitter, both counted from 1) with MATLAB-friendly dimensions:

=================  ====================================================
``coeff``          ``[n_rx, n_tx, n_path, n_snapshot]`` complex
``delay``          ``[n_path, n_snapshot]`` seconds, or
                   ``[n_rx, n_tx, n_path, n_snapshot]`` per antenna pair
``time``           ``[1, n_snapshot]`` seconds
``rx_position``    ``[3, n_snapshot]`` metres
``tx_position``    ``[3, 1]`` or ``[3, n_snapshot]`` metres
``loss_db``        ``[1, n_snapshot]`` or scalar
``par``            struct with the large-scale parameters and path angles
=================  ====================================================

plus ``fc``, ``name``, ``state``, ``los`` and ``version``.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np

__all__ = ["savemat", "loadmat", "save_channels", "load_channels", "channel_dims"]

_MI = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8",
       16: "u1", 17: "u2", 18: "u4"}
_MI_CODE = {"i1": 1, "u1": 2, "i2": 3, "u2": 4, "i4": 5, "u4": 6, "f4": 7, "f8": 9, "i8": 12, "u8": 13}
_MX = {6: "f8", 7: "f4", 8: "i1", 9: "u1", 10: "i2", 11: "u2", 12: "i4", 13: "u4", 14: "i8", 15: "u8"}
_MX_CODE = {v: k for k, v in _MX.items()}
_CELL, _STRUCT, _CHAR = 1, 2, 4
_MATRIX, _COMPRESSED = 14, 15
_LIMIT = 2 ** 32 - 1


# --------------------------------------------------------------------------- #
# writer
# --------------------------------------------------------------------------- #

def _element(code: int, data: bytes) -> bytes:
    if len(data) > _LIMIT:
        raise ValueError("a MAT-file (Level 5) variable cannot exceed 4 GB; split the channel "
                         "with Channel.split_snapshots")
    return struct.pack("<II", code, len(data)) + data + bytes(-len(data) % 8)


def _matrix(name: str, mx: int, dims, body: bytes, flags: int = 0) -> bytes:
    head = (_element(6, struct.pack("<II", mx | flags << 8, 0))
            + _element(5, np.asarray(dims, "<i4").tobytes())
            + _element(1, name.encode("ascii")))
    return _element(_MATRIX, head + body)


def _encode(name: str, v) -> bytes:
    if v is None:
        v = np.zeros((0, 0))
    if isinstance(v, str):
        d = np.frombuffer(v.encode("utf-16-le"), "<u2")
        return _matrix(name, _CHAR, (1 if d.size else 0, d.size), _element(17, d.tobytes()))
    if isinstance(v, dict):
        keys = [str(k) for k in v]
        for k in keys:
            if not re.fullmatch(r"[A-Za-z]\w{0,62}", k):
                raise ValueError(f"{k!r} is not a valid MATLAB field name")
        width = 64
        names = b"".join(k.encode("ascii").ljust(width, b"\0") for k in keys)
        body = struct.pack("<HHi", 5, 4, width) + _element(1, names)
        return _matrix(name, _STRUCT, (1, 1), body + b"".join(_encode("", x) for x in v.values()))
    if isinstance(v, (list, tuple)):
        return _matrix(name, _CELL, (1, len(v)), b"".join(_encode("", x) for x in v))
    a = np.asarray(v)
    if a.dtype.kind in "US":
        return _encode(name, a.item()) if a.ndim == 0 else _encode(name, [str(x) for x in a.ravel()])
    logical = a.dtype == bool
    if logical:
        a = a.astype("u1")
    cplx = a.dtype.kind == "c"
    if cplx:
        kind = "f4" if a.dtype == np.complex64 else "f8"
    else:
        kind = a.dtype.str[1:]
        if kind not in _MX_CODE:
            if a.dtype.kind not in "fiu":
                raise TypeError(f"cannot write {a.dtype} to a MAT-file")
            kind = "f8"
    dims = {0: (1, 1), 1: (1, a.size)}.get(a.ndim, a.shape)

    def part(x):
        return _element(_MI_CODE[kind], x.astype("<" + kind).tobytes(order="F"))
    body = part(a.real) + part(a.imag) if cplx else part(a)
    return _matrix(name, _MX_CODE[kind], dims, body, (8 if cplx else 0) | (2 if logical else 0))


def savemat(path, variables: dict, compress: bool = False):
    """Write ``variables`` (name -> array, number, text, list or dict) to a MAT-file.

    1-D arrays become row vectors, lists cell arrays and dicts structs.
    ``compress`` makes smaller files (MATLAB ``-v7``) that cannot be read in part
    without decompressing whole variables."""
    text = b"MATLAB 5.0 MAT-file, written by Propagon"
    with open(path, "wb") as f:
        f.write(text.ljust(116) + bytes(8) + struct.pack("<H", 0x0100) + b"IM")
        for k, v in variables.items():
            if not re.fullmatch(r"[A-Za-z]\w{0,62}", k):
                raise ValueError(f"{k!r} is not a valid MATLAB variable name")
            e = _encode(k, v)
            if compress:
                z = zlib.compress(e)
                e = struct.pack("<II", _COMPRESSED, len(z)) + z      # not padded, by definition
            f.write(e)


# --------------------------------------------------------------------------- #
# reader
# --------------------------------------------------------------------------- #

def _tag(buf, off, bo):
    """``(type, n_bytes, data offset, offset of the next element)``."""
    t, n = struct.unpack_from(bo + "II", buf, off)
    if t >> 16:                                             # small element: data inside the tag
        return t & 0xFFFF, t >> 16, off + 4, off + 8
    end = off + 8 + n
    return t, n, off + 8, end if t == _COMPRESSED else end + (-n % 8)


def _numbers(buf, off, bo):
    t, n, p, nxt = _tag(buf, off, bo)
    dt = np.dtype(bo + _MI[t])
    return np.frombuffer(buf, dt, n // dt.itemsize, p), nxt


def _header(buf, off, bo):
    flags, off = _numbers(buf, off, bo)
    dims, off = _numbers(buf, off, bo)
    nm, off = _numbers(buf, off, bo)
    f = int(flags[0])
    return f & 0xFF, f >> 8 & 0xFF, tuple(int(d) for d in dims), nm.tobytes().decode("ascii"), off


class _Lazy:
    """Numeric matrix that is read from the file when indexed (complex values come
    as two real parts, so reading them always makes a copy)."""

    def __init__(self, re_, im, dims, dtype, logical):
        self.re, self.im, self.shape, self.dtype, self.logical = re_, im, dims, dtype, logical

    def __getitem__(self, sel):
        v = self.re.reshape(self.shape, order="F")[sel]
        if self.im is not None:
            return v + 1j * self.im.reshape(self.shape, order="F")[sel]
        return np.array(v, dtype=bool if self.logical else self.dtype)


def _parse(buf, off, bo, lazy):
    """Value of the miMATRIX element at ``off`` and its name."""
    t, n, p, nxt = _tag(buf, off, bo)
    if t != _MATRIX:
        raise ValueError(f"unexpected element type {t} in the MAT-file")
    if n == 0:
        return "", np.zeros((0, 0)), nxt
    mx, flags, dims, name, p = _header(buf, p, bo)
    size = int(np.prod(dims))
    if mx == _CELL:
        out = []
        for _ in range(size):
            _, v, p = _parse(buf, p, bo, lazy)
            out.append(v)
        return name, out, nxt
    if mx == _STRUCT:
        width, p = _numbers(buf, p, bo)
        raw, p = _numbers(buf, p, bo)
        w = int(width[0])
        raw = raw.tobytes()
        keys = [raw[i:i + w].split(b"\0")[0].decode("ascii") for i in range(0, len(raw), w)]
        out = []
        for _ in range(size):
            d = {}
            for k in keys:
                _, d[k], p = _parse(buf, p, bo, lazy)
            out.append(d)
        return name, out[0] if size == 1 else out, nxt
    if mx == _CHAR:
        if size == 0:
            return name, "", nxt
        t2, n2, q, _ = _tag(buf, p, bo)
        raw = bytes(buf[q:q + n2])
        enc = {16: "utf-8", 17: "utf-16", 4: "utf-16", 18: "utf-32"}.get(t2, "latin-1")
        s = raw.decode(enc + ("-le" if bo == "<" else "-be") if "utf-8" not in enc and enc != "latin-1"
                       else enc)
        if dims[0] > 1:
            rows = np.array(list(s)).reshape(dims, order="F")
            return name, ["".join(r).rstrip() for r in rows], nxt
        return name, s, nxt
    if mx not in _MX:
        raise ValueError(f"variable {name!r} has the unsupported MATLAB class {mx} "
                         "(objects, sparse matrices and function handles cannot be read)")
    re_, p = _numbers(buf, p, bo)
    im = _numbers(buf, p, bo)[0] if flags & 8 else None
    v = _Lazy(re_, im, dims, np.dtype(_MX[mx]), bool(flags & 2))
    return name, v if lazy else v[...], nxt


def _variables(path, names, lazy):
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    if len(buf) < 128:
        raise ValueError("not a MAT-file")
    if bytes(buf[:8]) == b"\x89HDF\r\n\x1a\n" or b"MATLAB 7.3" in bytes(buf[:20]):
        raise ValueError("this is a -v7.3 (HDF5) file; save it with '-v7' in MATLAB")
    bo = {b"IM": "<", b"MI": ">"}.get(bytes(buf[126:128]))
    if bo is None:
        raise ValueError("not a Level 5 MAT-file")
    off = 128
    while off + 8 <= len(buf):
        t, n, p, nxt = _tag(buf, off, bo)
        src, q = buf, off
        if t == _COMPRESSED:
            if names is not None:                      # read the name from the first bytes only
                head = zlib.decompressobj().decompress(bytes(buf[p:p + min(n, 4096)]), 1024)
                nm = _header(head, 8, bo)[3]
                if nm not in names:
                    off = nxt
                    continue
            src, q = np.frombuffer(zlib.decompress(bytes(buf[p:p + n])), np.uint8), 0
        nm = _header(src, q + 8, bo)[3]
        if names is None or nm in names:
            _, v, _ = _parse(src, q, bo, lazy)
            yield nm, v
        off = nxt


def loadmat(path, names=None) -> dict:
    """Variables of a Level 5 MAT-file (``names``: only these). Arrays keep MATLAB's two or more
    dimensions, text becomes ``str``, cell arrays lists and structs dicts."""
    return dict(_variables(path, None if names is None else set(np.atleast_1d(names)), False))


# --------------------------------------------------------------------------- #
# channels
# --------------------------------------------------------------------------- #

def _to_struct(ch) -> dict:
    par = {k: float(v) for k, v in (ch.lsp or {}).items() if np.ndim(v) == 0}
    angles = {k: np.asarray(v) for k, v in ch.path_info.items()
              if isinstance(v, np.ndarray) and v.dtype.kind in "fiub"}
    d = ch.delays.T if ch.element_delays is None else np.moveaxis(ch.element_delays, 0, -1)
    out = dict(name=ch.name, version=ch.version, fc=float(ch.fc), state=str(ch.state), los=bool(ch.los),
               coeff=np.moveaxis(ch.coeff, 0, -1), delay=d, time=np.asarray(ch.times, float),
               rx_position=np.asarray(ch.rx_positions, float).T,
               tx_position=np.atleast_2d(np.asarray(ch.tx_position, float)).T,
               loss_db=np.asarray(ch.loss_db, float), par=dict(lsp=par, paths=angles))
    if ch.element_delays is not None:
        out["path_delay"] = ch.delays.T
    return out


def _items(channels):
    """``{(row, column): Channel}`` counted from 1, whatever container was given."""
    if hasattr(channels, "coeff"):
        return {(1, 1): channels}
    if isinstance(channels, dict):
        rows = list(dict.fromkeys(k[0] for k in channels))
        cols = list(dict.fromkeys(k[1] for k in channels))
        return {(rows.index(a) + 1, cols.index(b) + 1): c for (a, b), c in channels.items()}
    out = {}
    for i, row in enumerate(channels):
        for j, c in enumerate(row if isinstance(row, (list, tuple)) else [row]):
            if c is not None:
                out[(i + 1, j + 1)] = c
    return out


def save_channels(path, channels, compress: bool = False):
    """Write channels to a MAT-file: one :class:`~propagon.simulation.Channel`, a list, a
    nested list ``[rx][tx]`` or the dict returned by :meth:`Layout.get_channels`."""
    savemat(path, {f"ch_{i}_{j}": _to_struct(c) for (i, j), c in _items(channels).items()}, compress)


def _links(path):
    for nm, v in _variables(path, None, True):
        m = re.fullmatch(r"ch_(\d+)_(\d+)", nm)
        if m and isinstance(v, dict):
            yield (int(m[1]), int(m[2])), v


def channel_dims(path) -> dict:
    """Size of every stored link without reading any coefficients:
    ``{(row, column): (n_rx, n_tx, n_path, n_snapshot)}``."""
    return {k: (tuple(v["coeff"].shape) + (1, 1))[:4] for k, v in _links(path)}


def _pick(x):
    return slice(None) if x is None else (np.atleast_1d(x) if not isinstance(x, slice) else x)


def _all(x):
    return x[...] if isinstance(x, _Lazy) else x


def load_channels(path, rows=None, columns=None, rx=None, tx=None, snapshots=None,
                  params_only: bool = False) -> dict:
    """Channels of a file written by :func:`save_channels`: ``{(row, column): Channel}``.

    ``rows`` (receivers) and ``columns`` (transmitters) pick links, counted
    from 1 as in the file; ``rx``, ``tx`` and ``snapshots`` (indices or slices
    from 0) pick antennas and snapshots of every link. ``params_only`` returns the
    stored parameters (dicts) and leaves coefficients and delays on disk."""
    from .simulation import Channel
    rows = None if rows is None else set(np.atleast_1d(rows).tolist())
    cols = None if columns is None else set(np.atleast_1d(columns).tolist())
    r, t, s = _pick(rx), _pick(tx), _pick(snapshots)
    out = {}
    for key, d in _links(path):
        if (rows is not None and key[0] not in rows) or (cols is not None and key[1] not in cols):
            continue
        par = {g: {k: (_all(v).item() if _all(v).size == 1 and g == "lsp" else np.squeeze(_all(v)))
                   for k, v in d["par"].get(g, {}).items()} for g in ("lsp", "paths")}
        fc, los = float(_all(d["fc"]).item()), bool(_all(d["los"]).item())
        if params_only:
            out[key] = dict(name=d["name"], fc=fc, state=d["state"], los=los, version=d["version"],
                            loss_db=np.squeeze(_all(d["loss_db"])), **par)
            continue

        def full(v):                                     # MATLAB drops trailing dimensions of size 1
            v.shape = (tuple(v.shape) + (1, 1))[:4]
            return v

        def cut(v):
            a = full(v)[:, :, :, s]
            return np.moveaxis(a[r][:, t], -1, 0)
        coeff = cut(d["coeff"])
        elem = cut(d["delay"]) if "path_delay" in d else None
        delay = d["path_delay"] if elem is not None else d["delay"]
        pos, tpos = _all(d["tx_position"]).T, _all(d["rx_position"]).T
        loss = np.ravel(_all(d["loss_db"]))
        n = tpos.shape[0]
        out[key] = Channel(
            coeff=coeff, delays=delay[:, s].T, fc=fc, times=np.ravel(_all(d["time"]))[s],
            rx_positions=tpos[s], tx_position=pos[s] if len(pos) == n and n > 1 else pos[0],
            state=d["state"], los=los, loss_db=loss[s] if len(loss) == n and n > 1 else loss,
            lsp=par["lsp"], path_info=par["paths"], version=d["version"], name=d["name"],
            element_delays=elem)
    return out


def is_matfile(path) -> bool:
    """Whether ``path`` looks like a Level 5 MAT-file."""
    with Path(path).open("rb") as f:
        return f.read(128)[126:128] in (b"IM", b"MI")
