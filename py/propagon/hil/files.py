"""IQ recordings and playback files.

:func:`save_iq` writes a waveform for a signal generator or a radio, and
:func:`load_iq` reads one. The ending of the name chooses the format:

==================  ======================================================
``.sigmf-meta``     SigMF, the open format for recordings (two files:
``.sigmf-data``     the samples and their description)
``.wv``             signal generators of Rohde & Schwarz (SMW, SMBV, SMU)
``.wiq``, ``.bin``  signal generators of Keysight (MXG, EXG): 16-bit
                    integers, big-endian, I and Q in turn
``.cf32``           complex float32, little-endian: GNU Radio, UHD, srsRAN
``.cs16``, ``.sc16``  16-bit integers, little-endian: UHD, bladeRF
``.npz``            NumPy
==================  ======================================================

:func:`save_taps` writes the tapped delay line of a channel for lab channel
emulators. The makers do not publish the files of their emulators, so it
writes plain tables (``.csv``, ``.mat``, ``.npz``) for their import tools.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Recording", "load_iq", "save_iq", "save_taps"]


@dataclass
class Recording:
    """Samples ``(n_antennas, n)`` with their sample rate and centre frequency
    (Hz), or None where the file does not say. ``info``: what else it
    says."""
    samples: np.ndarray
    sample_rate: float | None = None
    frequency: float | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.samples = np.atleast_2d(np.asarray(self.samples)).astype(np.complex64, copy=False)

    @property
    def duration(self) -> float:
        """Seconds."""
        return self.samples.shape[1] / self.sample_rate


def _to_int16(x, scale):
    """Rows as 16-bit integers (n_antennas, 2 n) and the factor used."""
    v = np.ascontiguousarray(x).view(np.float32).reshape(x.shape[0], -1)
    peak = float(np.abs(v).max()) if v.size else 0.0
    if scale is None:
        scale = 1 / peak if peak > 0 else 1.0
    elif peak * scale > 1 + 1e-6:
        raise ValueError(f"the signal is {peak * scale:.2f} times full scale; use scale=None")
    return np.round(np.clip(v * scale, -1, 1) * 32767).astype(np.int16), scale


def _xor(data: bytes) -> int:
    x = 0xA50F74FF
    words = np.frombuffer(data, "<u4")
    return x ^ int(np.bitwise_xor.reduce(words)) if words.size else x


def _one(x, kind):
    if x.shape[0] != 1:
        raise ValueError(f"a {kind} file holds one antenna; write one file for each")


def save_iq(path, x, sample_rate: float, frequency: float | None = None, scale: float | None = None,
            description: str = "") -> Path:
    """Write the samples ``x`` ``(n,)`` or ``(n_antennas, n)``.

    ``scale``: factor for the integer formats, whose full scale is 1. Without
    it the highest value becomes full scale, as generators like it, and the
    ``.wv`` file says by how much the power lies below it. Returns the path."""
    path = Path(path)
    x = np.atleast_2d(np.asarray(x)).astype(np.complex64)
    if not np.isfinite(x.view(np.float32)).all():
        raise ValueError("the signal holds values that are not finite")
    kind = path.suffix.lower()
    if kind in (".sigmf-meta", ".sigmf-data", ".sigmf"):
        import hashlib

        from .. import __version__
        data, meta = path.with_suffix(".sigmf-data"), path.with_suffix(".sigmf-meta")
        raw = np.ascontiguousarray(x.T).astype("<c8").tobytes()
        data.write_bytes(raw)
        capture = {"core:sample_start": 0}
        if frequency is not None:
            capture["core:frequency"] = float(frequency)
        about = {"core:datatype": "cf32_le", "core:version": "1.2.0", "core:sample_rate": float(sample_rate),
                 "core:num_channels": x.shape[0], "core:recorder": f"Propagon {__version__}",
                 "core:sha512": hashlib.sha512(raw).hexdigest()}
        if description:
            about["core:description"] = description
        meta.write_text(json.dumps({"global": about, "captures": [capture], "annotations": []}, indent=2) + "\n", encoding="utf-8")
        return meta
    if kind == ".wv":
        _one(x, ".wv")
        v, _ = _to_int16(x, scale)
        raw = v.astype("<i2").tobytes()
        iq = v.reshape(-1, 2) / 32767
        power = (iq ** 2).sum(1)
        db = [-10 * np.log10(max(p, 1e-20)) for p in (power.mean(), power.max())] if power.size else [0, 0]
        note = re.sub(r"[{}]", "", description) or "Propagon"
        head = (f"{{TYPE: SMU-WV, {_xor(raw)}}}{{COMMENT: {note}}}{{LEVEL OFFS: {db[0]:.6f}, {db[1]:.6f}}}"
                f"{{CLOCK: {sample_rate:.6f}}}{{SAMPLES: {x.shape[1]}}}{{WAVEFORM-{len(raw) + 1}:#")
        path.write_bytes(head.encode("ascii", "replace") + raw + b"}")
        return path
    if kind in (".wiq", ".bin"):
        _one(x, "Keysight")
        path.write_bytes(_to_int16(x, scale)[0].astype(">i2").tobytes())
        return path
    if kind == ".cf32":
        path.write_bytes(np.ascontiguousarray(x.T).astype("<c8").tobytes())
        return path
    if kind in (".cs16", ".sc16"):
        v = _to_int16(x, scale)[0].reshape(x.shape[0], -1, 2).transpose(1, 0, 2)
        path.write_bytes(v.astype("<i2").tobytes())
        return path
    if kind == ".npz":
        np.savez(path, samples=x, sample_rate=float(sample_rate), frequency=np.nan if frequency is None else frequency)
        return path
    raise ValueError(f"unknown format {path.suffix!r}")


_SIGMF = {"f32": ("f4", 1.0), "f64": ("f8", 1.0), "i32": ("i4", 2.0 ** 31), "i16": ("i2", 2.0 ** 15), "i8": ("i1", 2.0 ** 7),
          "u8": ("u1", 2.0 ** 7), "u16": ("u2", 2.0 ** 15)}


def load_iq(path, sample_rate: float | None = None, n_antennas: int = 1) -> Recording:
    """Read a recording. ``sample_rate`` and ``n_antennas`` are for the
    formats that hold nothing but samples (``.cf32``, ``.cs16``, ``.bin``)."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind in (".sigmf-meta", ".sigmf-data", ".sigmf"):
        meta = json.loads(path.with_suffix(".sigmf-meta").read_text(encoding="utf-8"))
        g = meta["global"]
        m = re.fullmatch(r"c([fiu]\d+)(?:_(le|be))?", g["core:datatype"])
        if not m:
            raise ValueError(f"no complex samples: {g['core:datatype']}")
        code, full = _SIGMF[m[1]]
        v = np.frombuffer(path.with_suffix(".sigmf-data").read_bytes(), (">" if m[2] == "be" else "<") + code)
        v = (v.astype(float) - (full if code[0] == "u" else 0)) / full
        x = (v[::2] + 1j * v[1::2]).reshape(-1, g.get("core:num_channels", 1)).T
        f = (meta.get("captures") or [{}])[0].get("core:frequency")
        return Recording(x, g.get("core:sample_rate", sample_rate), f, g)
    if kind == ".wv":
        data = path.read_bytes()
        if not data.startswith(b"{TYPE:"):
            raise ValueError(f"{path.name} is not a .wv file")
        i = data.index(b"{WAVEFORM-")
        j = data.index(b"#", i) + 1
        size = int(data[i + 10:data.index(b":", i)]) - 1
        tags = dict(re.findall(r"\{([^:{}]+):\s*([^{}]*)\}", data[:i].decode("latin-1")))
        raw = data[j:j + size]
        check = tags["TYPE"].partition(",")[2].strip()
        if check.isdigit() and int(check) and int(check) != _xor(raw):
            raise ValueError(f"{path.name} is damaged: the checksum is wrong")
        v = np.frombuffer(raw, "<i2").astype(np.float32) / 32767
        return Recording(v[::2] + 1j * v[1::2], float(tags["CLOCK"]), None, tags)
    if kind == ".npz":
        with np.load(path) as z:
            f = float(z["frequency"])
            return Recording(z["samples"], float(z["sample_rate"]), None if np.isnan(f) else f)
    raw = path.read_bytes()
    if kind == ".cf32":
        x = np.frombuffer(raw, "<c8")
    elif kind in (".cs16", ".sc16", ".wiq", ".bin"):
        v = np.frombuffer(raw, ">i2" if kind in (".wiq", ".bin") else "<i2").astype(np.float32) / 32767
        x = v[::2] + 1j * v[1::2]
    else:
        raise ValueError(f"unknown format {path.suffix!r}")
    return Recording(x.reshape(-1, n_antennas).T, sample_rate)


def save_taps(path, channel, times=None) -> Path:
    """Write the tapped delay line of a ``channel`` (see
    :func:`~propagon.hil.as_source`) as a table for the import tool of a
    channel emulator, ``.csv``, ``.mat`` or ``.npz``.

    ``times`` (s): when to sample it; a recorded channel has its own. The
    table has the time, receive and transmit antenna, path, delay (ns) and the
    real and imaginary part of the gain. The mean power of an antenna pair is
    1; ``gain_db`` in the file is what was taken out."""
    from .emulator import PlaybackSource, as_source
    path, s = Path(path), as_source(channel)
    if times is None:
        times = s.times - s.times[0] if isinstance(s, PlaybackSource) else [0.0]
    times = np.atleast_1d(np.asarray(times, float))
    h = np.stack([s.at(t) for t in times])
    tau = np.stack([s.parts(t)[0][2] if isinstance(s, PlaybackSource) else s.delays for t in times])
    gain = float(getattr(s, "gain_db", 0.0))
    kind = path.suffix.lower()
    if kind == ".csv":
        _, R, U, P = h.shape
        t, r, u, p = (a.ravel() for a in np.meshgrid(times, range(R), range(U), range(P), indexing="ij"))
        d = np.broadcast_to(tau[:, None, None], h.shape).ravel() * 1e9
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# Propagon tapped delay line, gain_db={gain:.4f}\n"
                    "time_s,rx,tx,path,delay_ns,real,imag\n")
            f.writelines(f"{t:.9g},{r},{u},{p},{d:.6f},{re:.8g},{im:.8g}\n"
                         for t, r, u, p, d, re, im in zip(t, r, u, p, d, h.real.ravel(), h.imag.ravel()))
        return path
    out = {"coeff": h, "delays": tau, "times": times, "gain_db": np.array(gain)}
    if kind == ".npz":
        np.savez(path, **out)
    elif kind == ".mat":
        from ..matfile import savemat
        savemat(path, out)
    else:
        raise ValueError(f"unknown format {path.suffix!r}")
    return path
