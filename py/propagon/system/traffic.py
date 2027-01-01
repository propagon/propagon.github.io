"""Traffic models (Propagon System 1.0, module 2).

Packet arrivals for system-level simulation, from the 3GPP evaluation
methodologies:

* :class:`FullBuffer` - every user always has data.
* :class:`FTPModel1` - TR 36.814 Table A.2.1.3.1-1: users arrive by a Poisson
  process (``rate`` per cell and second) and download one file of 2 Mbytes
  (0.5 Mbytes optional).
* :class:`FTPModel2` - TR 36.814 Table A.2.1.3.1-2: a fixed number of users,
  each reading for an exponential time (mean 5 s) after a download ends,
  then requesting the next 0.5 Mbyte file (closed loop:
  :meth:`FTPModel2.next_arrival`).
* :class:`FTPModel3` - TR 36.872 / TR 36.889 tables: FTP model 2 except that
  the files of each user arrive by a Poisson process with rate ``rate`` per
  user and second (0.5 Mbytes).
* :class:`XRTraffic` - TR 38.838 V17.0.0 Clause 5.1.1 single-stream DL video
  model with the VR / AR (Table 5.3.1-1) and CG (Table 5.4.1-1) parameters:
  one packet per frame at ``fps`` with truncated-Gaussian size (mean
  R x 1e6 / F / 8 bytes, STD 10.5 %, range 50-150 %, or the optional 3 % /
  91-109 %), truncated-Gaussian jitter (STD 2 ms in [-4, 4] ms), a random
  per-user offset, the dual-eye-buffer option (Table 5.1.1.5-1) and the
  packet delay budget (10 ms VR/AR, 15 ms CG).
  ``"gaming"`` (immersive games) and ``"UL-video"`` (video sent by the
  users) are the values of TR 38.760-1 V1.0.0 Tables A.1-14 to A.1-16, the
  draft study on the 6G radio, where they stand in square brackets: 3GPP has
  not settled them.
* :class:`PeriodicTraffic` - fixed-size periodic packets, for example the
  XR UL pose/control stream (Table 5.2-1: 100 bytes every 4 ms, PDB 10 ms)
  or the audio/data stream of multi-stream option 2 (Table 5.1.2.2-1).
* :class:`VoIPTraffic` - telephone speech (R1-070674, used by TR 38.840 and
  the LTE and NR evaluations): talk spurts with a packet every 20 ms and
  pauses with a noise description every 160 ms.

``model.arrivals(n_ues, duration, seed)`` returns a :class:`Packets` table
sorted by time. Packet sizes are in bits, times and delay budgets in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MBYTE = 1e6 * 8.0   # bits (3GPP FTP models use 1 Mbyte = 10^6 bytes)


def truncated_normal(rng, mean, std, lo, hi, size):
    """Gaussian samples truncated to [lo, hi] (rejection sampling)."""
    size = int(size)
    out = np.empty(size)
    n = 0
    while n < size:
        x = rng.normal(mean, std, max(2 * (size - n), 16))
        x = x[(x >= lo) & (x <= hi)]
        k = min(len(x), size - n)
        out[n:n + k] = x[:k]
        n += k
    return out


@dataclass
class Packets:
    """Packet arrivals: user index, arrival time (s), size (bits), packet
    delay budget (s, ``inf`` when none), flow index and direction.
    ``names`` and ``flow_dir`` give each flow's name and link direction
    (``"DL"`` or ``"UL"``); ``direction`` is the common direction of all
    flows, or ``"mixed"``."""

    ue: np.ndarray
    t: np.ndarray
    bits: np.ndarray
    pdb: np.ndarray
    flow: np.ndarray
    names: list = field(default_factory=list)
    direction: str = "DL"
    flow_dir: list | None = None

    def __post_init__(self):
        if self.flow_dir is None:
            self.flow_dir = [self.direction] * max(len(self.names), 1)

    def __len__(self):
        return len(self.t)

    @classmethod
    def empty(cls, names=None, direction="DL"):
        z = np.zeros(0)
        return cls(z.astype(int), z, z, z, z.astype(int), list(names or []), direction)

    def _subset(self, keep) -> "Packets":
        return Packets(self.ue[keep], self.t[keep], self.bits[keep], self.pdb[keep], self.flow[keep],
                       self.names, self.direction, self.flow_dir)

    def sort(self) -> "Packets":
        return self._subset(np.argsort(self.t, kind="stable"))

    def only(self, direction: str) -> "Packets":
        """The packets of the flows in one link direction (``"DL"`` / ``"UL"``)."""
        fl = np.array([d == direction for d in self.flow_dir], bool)
        p = self._subset(fl[self.flow] if len(self) else np.zeros(0, bool))
        p.direction = direction
        return p

    def named(self, name: str, direction: str | None = None) -> "Packets":
        """The same packets as one flow called ``name``, in the link direction
        ``direction`` (default: the one they have). Network simulations report
        and the protocol stack configures flows by name."""
        d = direction or self.direction
        if d not in ("DL", "UL"):
            raise ValueError(f"a flow has the direction 'DL' or 'UL', not {d!r}")
        return Packets(self.ue, self.t, self.bits, self.pdb, np.zeros(len(self), int), [name], d)

    @staticmethod
    def concat(parts) -> "Packets":
        parts = [p for p in parts if p is not None]
        if not parts:
            return Packets.empty()
        names, dirs, flows = [], [], []
        for p in parts:
            off = len(names)
            names += p.names or ["flow"]
            dirs += p.flow_dir or [p.direction]
            flows.append(p.flow + off)
        common = dirs[0] if len(set(dirs)) == 1 else "mixed"
        return Packets(np.concatenate([p.ue for p in parts]), np.concatenate([p.t for p in parts]),
                       np.concatenate([p.bits for p in parts]), np.concatenate([p.pdb for p in parts]),
                       np.concatenate(flows), names, common, dirs).sort()

    def offered_bps(self, duration: float, n_ues: int | None = None) -> float:
        """Mean offered rate (bit/s), per user when ``n_ues`` is given."""
        r = self.bits.sum() / max(duration, 1e-12)
        return r / n_ues if n_ues else r

    def summary(self, duration: float) -> dict:
        return dict(packets=len(self), mbit=round(float(self.bits.sum() / 1e6), 3),
                    mean_bytes=round(float(self.bits.mean() / 8), 1) if len(self) else 0.0,
                    offered_mbps=round(self.offered_bps(duration) / 1e6, 3),
                    users=int(len(np.unique(self.ue))), flows=self.names, directions=self.flow_dir)


class TrafficModel:
    """Base class of the traffic models: :meth:`arrivals` draws the packets of ``n_ues`` users over ``duration`` seconds."""
    full_buffer = False
    direction = "DL"
    name = "traffic"

    def arrivals(self, n_ues: int, duration: float, seed: int | None = 0, rng=None, **kw) -> Packets:
        raise NotImplementedError

    def offered_bps_per_ue(self) -> float:
        """Mean offered rate per user (bit/s), where it is defined."""
        return np.nan


@dataclass
class FullBuffer(TrafficModel):
    """Every user always has data to send (no arrivals)."""
    full_buffer = True
    name = "full buffer"

    def arrivals(self, n_ues, duration, seed=0, rng=None, **kw):
        return Packets.empty([self.name], self.direction)

    def offered_bps_per_ue(self):
        return np.inf


@dataclass
class FTPModel1(TrafficModel):
    """TR 36.814 Table A.2.1.3.1-1: Poisson user arrivals at ``rate`` per cell
    and second, each downloading one file of ``file_bytes`` (2 Mbytes; 0.5
    optional). In a fixed drop, an arriving user is one of the dropped users
    chosen at random (keep the drop large compared with the number of
    simultaneously active users)."""
    rate: float = 0.5
    file_bytes: float = 2e6
    name = "FTP model 1"

    def arrivals(self, n_ues, duration, seed=0, rng=None, n_cells: int = 1, **kw):
        rng = rng or np.random.default_rng(seed)
        n = rng.poisson(self.rate * n_cells * duration)
        t = np.sort(rng.uniform(0.0, duration, n))
        ue = rng.integers(0, n_ues, n)
        return Packets(ue, t, np.full(n, self.file_bytes * 8.0), np.full(n, np.inf), np.zeros(n, int),
                       [self.name], self.direction)

    def offered_bps_per_cell(self):
        return self.rate * self.file_bytes * 8.0


@dataclass
class FTPModel2(TrafficModel):
    """TR 36.814 Table A.2.1.3.1-2: ``K`` users per cell (all dropped users),
    files of ``file_bytes`` (0.5 Mbytes); after each download a user reads
    for an exponential time with mean ``reading_s`` (5 s) and then requests
    the next file. :meth:`arrivals` gives the first request of every user;
    the simulator calls :meth:`next_arrival` when a download completes."""
    file_bytes: float = 0.5e6
    reading_s: float = 5.0
    name = "FTP model 2"
    closed_loop = True

    def arrivals(self, n_ues, duration, seed=0, rng=None, **kw):
        rng = rng or np.random.default_rng(seed)
        t = rng.exponential(self.reading_s, n_ues)
        m = t < duration
        ue = np.arange(n_ues)[m]
        return Packets(ue, t[m], np.full(m.sum(), self.file_bytes * 8.0), np.full(m.sum(), np.inf),
                       np.zeros(m.sum(), int), [self.name], self.direction).sort()

    def next_arrival(self, t_done: float, rng) -> float:
        return t_done + rng.exponential(self.reading_s)


@dataclass
class FTPModel3(TrafficModel):
    """TR 36.872 / TR 36.889 FTP model 3: files of ``file_bytes`` (0.5
    Mbytes) arrive for every user by a Poisson process of ``rate`` files per
    second; the transfer time counts from the arrival in the queue."""
    rate: float = 1.0
    file_bytes: float = 0.5e6
    name = "FTP model 3"

    def arrivals(self, n_ues, duration, seed=0, rng=None, **kw):
        rng = rng or np.random.default_rng(seed)
        n = rng.poisson(self.rate * duration, n_ues).astype(np.intp)       # intp: 32-bit builds (Pyodide)
        ue = np.repeat(np.arange(n_ues), n)
        t = rng.uniform(0.0, duration, ue.size)
        return Packets(ue, t, np.full(ue.size, self.file_bytes * 8.0), np.full(ue.size, np.inf),
                       np.zeros(ue.size, int), [self.name], self.direction).sort()

    def offered_bps_per_ue(self):
        return self.rate * self.file_bytes * 8.0


XR_APPS = {
    # TR 38.838 Table 5.3.1-1 (VR), 5.5.1 (AR DL = VR DL), Table 5.4.1-1 (CG): baseline values
    "VR": dict(rate_mbps=(30.0, 45.0), fps=60.0, pdb_ms=10.0),
    "AR": dict(rate_mbps=(30.0, 45.0), fps=60.0, pdb_ms=10.0),
    "CG": dict(rate_mbps=(30.0, 8.0), fps=60.0, pdb_ms=15.0),
    # TR 38.760-1 V1.0.0 (draft, not settled) Tables A.1-14 / A.1-15 and A.1-16: the first value of each list
    "GAMING": dict(rate_mbps=(100.0, 300.0, 500.0), fps=90.0, pdb_ms=15.0, size=(0.25, 0.25, 3.0)),
    "UL-VIDEO": dict(rate_mbps=(20.0, 60.0, 100.0), fps=15.0, pdb_ms=10.0, jitter=None, direction="UL",
                     size=(0.105, 0.5, 1.5), size_2=(0.25, 0.25, 3.0)),
}


@dataclass
class XRTraffic(TrafficModel):
    """TR 38.838 single-stream XR video (Clause 5.1.1).

    ``app``: ``"VR"``, ``"AR"`` or ``"CG"`` (sets the default data rate, frame
    rate and PDB), or from the draft TR 38.760-1 V1.0.0, not settled by 3GPP:
    ``"gaming"`` (immersive games: 100, 300 or 500 Mbit/s, 90 or 120 frames/s,
    15 ms, or 10 or 30 ms, frames of 25 to 300 % of the mean) and
    ``"UL-video"`` (sent by the users: 20, 60 or 100 Mbit/s, 15 or 30
    frames/s, 10 or 15 ms; ``size_model="optional"`` takes the draft's second
    candidate for the frame size); ``rate_mbps``, ``fps``, ``pdb_ms`` override them.
    ``size_model``: ``"baseline"`` (STD 10.5 %, 50-150 % of the mean) or
    ``"optional"`` (3 %, 91-109 %; dual eye: 4 %, 88-112 %). ``jitter``:
    ``"baseline"`` (STD 2 ms in [-4, 4] ms), ``"optional"`` ([-5, 5] ms) or
    ``None``; ``"default"`` is the baseline, and none for ``"UL-video"``, where it
    is optional. ``dual_eye``: separate left / right eye packets (twice the
    frame rate, half the size). ``success_rate``: packet success requirement
    X (99 %)."""
    app: str = "VR"
    rate_mbps: float | None = None
    fps: float | None = None
    pdb_ms: float | None = None
    size_model: str = "baseline"
    jitter: str | None = "default"
    dual_eye: bool = False
    success_rate: float = 0.99

    def __post_init__(self):
        a = XR_APPS[self.app.upper()]
        self.rate_mbps = float(self.rate_mbps if self.rate_mbps is not None else a["rate_mbps"][0])
        self.fps = float(self.fps if self.fps is not None else a["fps"])
        self.pdb_ms = float(self.pdb_ms if self.pdb_ms is not None else a["pdb_ms"])
        self.direction = a.get("direction", "DL")
        if self.jitter == "default":
            self.jitter = a.get("jitter", "baseline")
        if self.app.upper() == "GAMING" and self.size_model != "baseline":
            raise ValueError("gaming has one size model, 'baseline'")
        self.name = f"XR {self.app.upper()} {self.rate_mbps:g} Mbps {self.fps:g} fps"

    @property
    def packet_rate(self) -> float:
        return self.fps * (2 if self.dual_eye else 1)

    @property
    def mean_bytes(self) -> float:
        """M = R x 1e6 / F / 8 (Table 5.1.1.1-1), or / (2F) for dual eye buffer."""
        return self.rate_mbps * 1e6 / self.packet_rate / 8.0

    def size_params(self):
        a = XR_APPS[self.app.upper()]
        if "size" in a:
            return a["size"] if self.size_model == "baseline" else a["size_2"]
        if self.size_model == "baseline":
            return 0.105, 0.5, 1.5
        return (0.04, 0.88, 1.12) if self.dual_eye else (0.03, 0.91, 1.09)

    def jitter_params(self):
        if self.jitter is None:
            return None
        return (2.0, 4.0) if self.jitter == "baseline" else (2.0, 5.0)

    def arrivals(self, n_ues, duration, seed=0, rng=None, **kw):
        rng = rng or np.random.default_rng(seed)
        per = 1.0 / self.packet_rate
        n_k = int(np.ceil(duration / per)) + 2
        off = rng.uniform(0.0, per, n_ues)                    # UE-specific offset
        k = np.arange(1, n_k + 1)
        t = off[:, None] + k[None] * per                      # (U, n_k)
        jp = self.jitter_params()
        if jp is not None:
            t = t + truncated_normal(rng, 0.0, jp[0], -jp[1], jp[1], t.size).reshape(t.shape) / 1e3
        sd, lo, hi = self.size_params()
        m = self.mean_bytes
        size = truncated_normal(rng, m, sd * m, lo * m, hi * m, t.size).reshape(t.shape) * 8.0
        ue = np.repeat(np.arange(n_ues), n_k).reshape(t.shape)
        keep = (t >= 0) & (t < duration)
        return Packets(ue[keep], t[keep], size[keep], np.full(keep.sum(), self.pdb_ms / 1e3),
                       np.zeros(keep.sum(), int), [self.name], self.direction).sort()

    def offered_bps_per_ue(self):
        return self.rate_mbps * 1e6


@dataclass
class PeriodicTraffic(TrafficModel):
    """Fixed-size packets every ``period_ms`` with a random offset per user:
    ``PeriodicTraffic.pose_ul()`` (TR 38.838 Table 5.2-1) or
    ``PeriodicTraffic.audio(rate_mbps)`` (Table 5.1.2.2-1)."""
    period_ms: float = 4.0
    size_bytes: float = 100.0
    pdb_ms: float = 10.0
    direction: str = "UL"
    name: str = "periodic"

    @classmethod
    def pose_ul(cls):
        return cls(4.0, 100.0, 10.0, "UL", "XR pose/control UL")

    @classmethod
    def audio(cls, rate_mbps: float = 0.756):
        # packet size R x 1e6 x P / 1000 / 8 bytes, P = 10 ms, PDB 30 ms
        return cls(10.0, rate_mbps * 1e6 * 10.0 / 1000 / 8, 30.0, "DL", f"XR audio/data {rate_mbps:g} Mbps")

    def arrivals(self, n_ues, duration, seed=0, rng=None, **kw):
        rng = rng or np.random.default_rng(seed)
        per = self.period_ms / 1e3
        n_k = int(np.ceil(duration / per)) + 1
        t = rng.uniform(0, per, n_ues)[:, None] + np.arange(n_k)[None] * per
        ue = np.repeat(np.arange(n_ues), n_k).reshape(t.shape)
        keep = t < duration
        return Packets(ue[keep], t[keep], np.full(keep.sum(), self.size_bytes * 8.0),
                       np.full(keep.sum(), self.pdb_ms / 1e3), np.zeros(keep.sum(), int), [self.name],
                       self.direction).sort()

    def offered_bps_per_ue(self):
        return self.size_bytes * 8.0 / (self.period_ms / 1e3)


@dataclass
class VoIPTraffic(TrafficModel):
    """Speech with the AMR codec at 12.2 kbit/s (R1-070674): in a talk spurt
    a packet of ``speech_bytes`` every 20 ms, in a pause a silence
    descriptor of ``sid_bytes`` every 160 ms. After every frame the state
    changes with probability ``change`` in either direction, which gives 2 s
    of each on average. ``pdb_ms``: packet delay budget (5QI 1)."""
    change: float = 0.01
    speech_bytes: float = 40.0
    sid_bytes: float = 15.0
    pdb_ms: float = 100.0
    direction: str = "DL"
    name: str = "VoIP"

    def arrivals(self, n_ues, duration, seed=0, rng=None, **kw):
        rng = rng or np.random.default_rng(seed)
        n_k = int(np.ceil(duration / 0.020)) + 1
        phase = rng.uniform(0.0, 0.020, n_ues)
        flips = rng.random((n_ues, n_k)) < self.change
        flips[:, 0] = rng.random(n_ues) < 0.5                          # talking or silent at the start
        k = np.arange(n_k)
        silent = np.cumsum(flips, axis=1) % 2 == 1
        since = k - np.maximum.accumulate(np.where(flips | (k == 0), k, 0), axis=1)
        t = phase[:, None] + 0.020 * k
        keep = (t < duration) & (~silent | (since % 8 == 0))
        ue = np.repeat(np.arange(n_ues), n_k).reshape(t.shape)
        m = int(keep.sum())
        return Packets(ue[keep], t[keep], np.where(silent, self.sid_bytes, self.speech_bytes)[keep] * 8.0,
                       np.full(m, self.pdb_ms / 1e3), np.zeros(m, int), [self.name], self.direction).sort()

    def offered_bps_per_ue(self):
        return 0.5 * 8 * (self.speech_bytes / 0.020 + self.sid_bytes / 0.160)


def mixed_arrivals(models, n_ues: int, duration: float, seed: int | None = 0, groups=None, **kw) -> Packets:
    """Arrivals of several models together. ``groups``: per model an array
    of user indices (default: every model for every user)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, m in enumerate(models):
        idx = np.arange(n_ues) if groups is None else np.asarray(groups[i])
        p = m.arrivals(len(idx), duration, rng=rng, **kw)
        p.ue = idx[p.ue] if len(p) else p.ue
        parts.append(p)
    return Packets.concat(parts)
