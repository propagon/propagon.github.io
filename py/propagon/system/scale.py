"""Propagon System at scale: batched link abstraction and distributed runs.

System 3.0, module 2 (System 2.2).

* :class:`BatchedAbstraction` evaluates the MIESM link abstraction of
  :class:`propagon.system.abstraction.MIESMAbstraction` for many transport
  blocks or users at once: effective SINR, BLER, link adaptation and
  expected throughput as array operations on the selected Propagon compute
  backend (NumPy, or PyTorch / CuPy on a GPU through
  :func:`propagon.set_backend`). It gives the same numbers as the scalar
  abstraction (to rounding) and is what :func:`snapshot_throughput` uses
  to turn the per-PRB SINR of hundreds of thousands of users into rates.
* :class:`Campaign` runs a grid of simulation jobs (any importable function
  and keyword arguments) serially, on local processes, or as a SLURM job
  array on a cluster, with a result cache that lets an interrupted campaign
  resume. Every job's seed is derived from the campaign's root seed and the
  job's own parameters (:func:`job_seed`, NumPy ``SeedSequence``), so a
  result does not depend on the number of workers, the order of the jobs,
  or which other jobs are in the grid.

Command line (for the cluster)::

    python -m propagon.system.run_job run    campaign.json 17   # job 17 (e.g. $SLURM_ARRAY_TASK_ID)
    python -m propagon.system.run_job status campaign.json
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .abstraction import (_SNR_DB, MIESMAbstraction, _bicm_curves, _bicm_inverse_grid, code_blocks)

__all__ = ["BatchedAbstraction", "snapshot_throughput", "Campaign", "Job", "job_seed", "run_job_file",
           "drop_geometry"]


# --------------------------------------------------------------------------- #
# batched abstraction
# --------------------------------------------------------------------------- #

def _xp_of(backend):
    if backend is None:
        from ..backend import get_backend
        backend = get_backend()
    return backend


class BatchedAbstraction:
    """The MIESM abstraction for whole arrays of transmissions.

    ``base``: the :class:`MIESMAbstraction` whose MCS table, slot format and
    implementation loss are used (default: a new one); ``backend``: a
    :class:`propagon.backend.Backend` (default: the active one). Inputs are
    NumPy (or backend) arrays; outputs are NumPy unless ``as_numpy=False``.

    The BICM capacity and dispersion curves are tabulated on a uniform SNR
    grid, so their lookup is index arithmetic, and the inverse uses
    ``searchsorted``: both work the same on every backend."""

    def __init__(self, base: MIESMAbstraction | None = None, backend=None):
        self.base = base or MIESMAbstraction()
        self.be = _xp_of(backend)
        self._tab = {}

    # -- tables on the device ------------------------------------------------
    def _tables(self, qm: int):
        if qm not in self._tab:
            C, V = _bicm_curves(int(qm))
            Ck, xk = _bicm_inverse_grid(int(qm))
            a = self.be.asarray
            self._tab[qm] = (a(C), a(V), a(Ck), a(xk))
        return self._tab[qm]

    def _interp_uniform(self, x_db, y):
        """np.interp on the uniform grid :data:`_SNR_DB` (clamped ends)."""
        xp = self.be.xp
        x0, dx, n = float(_SNR_DB[0]), float(_SNR_DB[1] - _SNR_DB[0]), len(_SNR_DB)
        p = (x_db - x0) / dx
        p = xp.clip(p, 0.0, n - 1.0)
        i = xp.clip(xp.floor(p), 0, n - 2)
        f = p - i
        i = i.long() if hasattr(i, "long") else i.astype(np.int64)
        return y[i] * (1 - f) + y[i + 1] * f

    def _interp_sorted(self, c, xs, ys):
        """np.interp(c, xs, ys) for increasing ``xs`` (clamped ends)."""
        xp = self.be.xp
        n = xs.shape[0]
        j = xp.searchsorted(xs, c)
        j = xp.clip(j, 1, n - 1)
        x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        f = xp.clip((c - x0) / (x1 - x0), 0.0, 1.0)
        return y0 + f * (y1 - y0)

    def _db(self, s):
        xp = self.be.xp
        return 10.0 * xp.log10(xp.clip(s, 1e-30, None))

    def effective_sinr(self, sinr, qm, mask=None, as_numpy: bool = True):
        """MIESM effective SINR (linear) of every row of ``sinr`` (B, N) with
        modulation orders ``qm`` (B,) or one int; ``mask`` (B, N) marks the
        samples that belong to each row (ragged allocations)."""
        be, xp = self.be, self.be.xp
        S = be.asarray(np.asarray(sinr, float) if not hasattr(sinr, "device") else sinr)
        if S.ndim == 1:
            S = S[None]
        B, N = S.shape
        M = None if mask is None else be.asarray(np.asarray(mask, float))
        qv = np.broadcast_to(np.asarray(qm, int), (B,))
        x = self._db(S)
        out = xp.zeros(B, dtype=be.fdtype) if hasattr(xp, "zeros") else None
        for q in np.unique(qv):
            rows = np.flatnonzero(qv == q)
            C, _, Ck, xk = self._tables(int(q))
            r = be.asarray(rows.astype(float)).long() if be.name == "torch" else xp.asarray(rows)
            ci = self._interp_uniform(x[r], C)
            if M is None:
                cm = ci.mean(-1)
            else:
                w = M[r]
                cm = (ci * w).sum(-1) / xp.clip(w.sum(-1), 1e-30, None)
            out[r] = 10.0 ** (self._interp_sorted(cm, Ck, xk) / 10.0)
        return be.to_numpy(out) if as_numpy else out

    def bler(self, sinr_eff, mcs, tbs_bits, n_re, as_numpy: bool = True):
        """Transport block error probability (B,) at effective SINRs (B,) for
        MCS indices, TBS (bits) and data REs of all layers (B,), as
        :meth:`MIESMAbstraction.bler`."""
        be, xp = self.be, self.be.xp
        mcs = np.asarray(mcs, int).ravel()
        tbs_bits = np.broadcast_to(np.asarray(tbs_bits, int), mcs.shape)
        n_re = np.broadcast_to(np.asarray(n_re, float), mcs.shape)
        table = self.base.mcs
        qm = np.array([table[m].qm for m in mcs], int)
        rate = np.array([table[m].rate for m in mcs], float)
        ncb, k = np.ones(mcs.shape), np.ones(mcs.shape)
        pairs, inv = np.unique(np.stack([tbs_bits.astype(float), rate]), axis=1, return_inverse=True)
        cb = np.array([code_blocks(int(tb), float(r)) for tb, r in pairs.T], float).reshape(-1, 2)
        ncb, k = cb[inv.ravel(), 0], cb[inv.ravel(), 1]
        n = np.maximum(qm * n_re / ncb, 1.0)
        x = self._db(be.asarray(np.asarray(sinr_eff, float).ravel())) - self.base.impl_loss_db
        c = xp.zeros_like(x)
        v = xp.zeros_like(x)
        for q in np.unique(qm):
            rows = np.flatnonzero(qm == q)
            r = be.asarray(rows.astype(float)).long() if be.name == "torch" else xp.asarray(rows)
            C, V, _, _ = self._tables(int(q))
            c[r] = self._interp_uniform(x[r], C)
            v[r] = self._interp_uniform(x[r], V)
        nn, kk, nc = be.asarray(n), be.asarray(k), be.asarray(ncb)
        z = (nn * c - kk + 0.5 * xp.log2(nn)) / xp.sqrt(nn * v)
        p_cb = 0.5 * _erfc(xp, z / math.sqrt(2.0))
        out = 1.0 - (1.0 - p_cb) ** nc
        return be.to_numpy(out) if as_numpy else out

    def select_mcs(self, sinr, n_prb, target_bler: float = 0.1, offset_db=0.0, layers: int = 1, mask=None):
        """Link adaptation for every row of ``sinr`` (B, N): the highest MCS
        whose AWGN threshold for ``target_bler`` over ``n_prb`` PRBs lies
        below the row's effective SINR plus ``offset_db``, as
        :meth:`LinkAbstraction.select_mcs` (without ``max_bits``). Returns
        (MCS (B,), TBS (B,), effective SINR in dB for that MCS (B,)); MCS 0
        when none meets the target."""
        S = np.atleast_2d(np.asarray(sinr, float))
        B = S.shape[0]
        thr = self.base.thresholds_db(int(n_prb), target_bler, layers)
        tb = self.base.tbs_list(int(n_prb), layers)
        qms = np.array([m.qm for m in self.base.mcs])
        off = np.broadcast_to(np.asarray(offset_db, float), (B,))
        eff = {int(q): 10 * np.log10(np.maximum(self.effective_sinr(S, int(q), mask), 1e-30)) + off
               for q in np.unique(qms)}
        E = np.stack([eff[int(q)] for q in qms], 1)                   # (B, n_mcs)
        ok = E >= thr[None]
        idx = np.where(ok.any(1), ok.shape[1] - 1 - np.argmax(ok[:, ::-1], 1), 0)
        return (np.array([self.base.mcs[i].index for i in idx]), tb[idx], E[np.arange(B), idx])


def _erfc(xp, x):
    if hasattr(xp, "special") and hasattr(xp.special, "erfc"):          # torch
        return xp.special.erfc(x)
    try:
        from scipy.special import erfc
        if xp is np:
            return erfc(x)
    except ImportError:                                                 # pragma: no cover
        pass
    if xp is np:
        return np.vectorize(math.erfc, otypes=[float])(x)
    import cupyx.scipy.special as cs                                     # pragma: no cover
    return cs.erfc(x)


def snapshot_throughput(sinr_prb, n_prb: int | None = None, abstraction: BatchedAbstraction | None = None,
                        slot_s: float = 0.5e-3, target_bler: float = 0.1, layers: int = 1, share=1.0,
                        chunk: int = 65536) -> dict:
    """Full-buffer rates of many users from their per-PRB SINR (linear)
    ``sinr_prb`` (U, N): link adaptation over all ``n_prb`` (default N)
    PRBs, the expected throughput TBS x (1 - BLER) / slot, times the share
    of the resources a user gets (``share``: scalar or (U,), for example 1
    / users per cell for round robin). Rows are processed in chunks of
    ``chunk`` users. Returns dict(mcs, tbs, bler, eff_db, rate_bps)."""
    ab = abstraction or BatchedAbstraction()
    S = np.atleast_2d(np.asarray(sinr_prb, float))
    U, N = S.shape
    n_prb = int(n_prb or N)
    out = {k: np.empty(U) for k in ("mcs", "tbs", "bler", "eff_db")}
    n_re = ab.base.n_re(n_prb) * layers
    for a in range(0, U, chunk):
        b = min(U, a + chunk)
        m, tb, e = ab.select_mcs(S[a:b], n_prb, target_bler, layers=layers)
        out["mcs"][a:b], out["tbs"][a:b], out["eff_db"][a:b] = m, tb, e
        out["bler"][a:b] = ab.bler(10 ** (e / 10), m, tb, n_re)
    out["mcs"] = out["mcs"].astype(int)
    out["rate_bps"] = out["tbs"] * (1 - out["bler"]) / slot_s * np.broadcast_to(np.asarray(share, float), (U,))
    return out


def drop_geometry(preset: str = "38.901-UMa", per_cell: int = 10, fc: float | None = None, seed: int = 0,
                  percentiles=(5, 50, 95), full: bool = False) -> dict:
    """One user drop of a preset network (:meth:`Network.preset`) with its
    large-scale link budget: percentiles of coupling gain and geometry (dB)
    and the full-buffer rate of every user from :func:`snapshot_throughput`
    on a flat channel (geometry SINR on every PRB of 20 MHz at 15 kHz,
    round robin over the users of a cell). A cheap job for campaigns;
    ``full`` adds every user's geometry and rate."""
    from .budget import link_budget
    from .network import Network
    net = Network.preset(preset, fc=fc, seed=seed)
    ues = net.drop_ues(per_cell=per_cell, seed=seed)
    lb = link_budget(net, ues, seed=seed)
    g = np.asarray(lb.geometry_db, float)
    cg = np.asarray(lb.coupling_serving_db, float)
    n_prb = 106
    th = snapshot_throughput(np.broadcast_to(10 ** (g[:, None] / 10), (len(g), n_prb)), n_prb=n_prb,
                             slot_s=1e-3, share=1.0 / per_cell)
    q = list(percentiles)
    extra = dict(geometry_all_db=g, rate_all_mbps=th["rate_bps"] / 1e6) if full else {}
    return dict(**extra, preset=preset, per_cell=per_cell, seed=seed, n_users=int(len(g)),
                geometry_db=np.percentile(g, q).tolist(), coupling_db=np.percentile(cg, q).tolist(),
                rate_mbps=(np.percentile(th["rate_bps"], q) / 1e6).tolist(), mean_rate_mbps=float(th["rate_bps"].mean() / 1e6))


# --------------------------------------------------------------------------- #
# campaigns
# --------------------------------------------------------------------------- #

def _canon(obj):
    """JSON text of keyword arguments with sorted keys (numbers, strings,
    lists, dicts, None)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=lambda o: o.tolist()
                      if hasattr(o, "tolist") else str(o))


def job_seed(root_seed: int, params: dict, replica: int = 0) -> int:
    """The seed of one job: NumPy ``SeedSequence(root_seed)`` spawned with
    the job's parameters (a hash of their sorted JSON) and replica number,
    as a 31-bit int. It depends only on these, never on the job's position
    in the grid or on the number of workers."""
    h = int(hashlib.sha256(_canon(params).encode()).hexdigest()[:8], 16)
    ss = np.random.SeedSequence(int(root_seed), spawn_key=(h, int(replica)))
    return int(ss.generate_state(1, np.uint32)[0] & 0x7FFFFFFF)


@dataclass
class Job:
    """One run of a campaign: ``params`` (keyword arguments without the
    seed), ``replica`` and the derived ``seed``; ``key`` names its cache
    file."""
    params: dict
    replica: int
    seed: int
    key: str


def _resolve(fn: str):
    mod, _, name = fn.partition(":")
    f = importlib.import_module(mod)
    for part in name.split("."):
        f = getattr(f, part)
    return f


def _call(fn: str, params: dict, seed: int, seed_arg: str | None):
    kw = dict(params)
    if seed_arg:
        kw[seed_arg] = seed
    return _resolve(fn)(**kw)


def _proc_job(a):
    fn, params, seed, seed_arg, path, threads = a
    if threads:
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    t0 = time.time()
    res = _call(fn, params, seed, seed_arg)
    dt = time.time() - t0
    if path:
        _save(path, res, dt)
    return res, dt


def _save(path, res, dt):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(dict(result=res, seconds=dt), protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, p)                                                  # atomic: a crash leaves no half file


@dataclass
class Campaign:
    """A grid of simulation jobs.

    ``fn``: the function as ``"module:function"`` (it must be importable on
    every worker and return a picklable result); ``grid``: dict of
    parameter name -> list of values (every combination is a job) or a list
    of keyword-argument dicts; ``replicas``: independent seeds per
    parameter set; ``root_seed``; ``seed_arg``: the function's seed argument
    (None: no seed is passed); ``fixed``: keyword arguments common to all
    jobs (part of the seed hash); ``cache``: directory for one result file
    per job (resume, cluster runs)."""
    fn: str
    grid: dict | list
    replicas: int = 1
    root_seed: int = 0
    seed_arg: str | None = "seed"
    fixed: dict = field(default_factory=dict)
    cache: str | None = None

    def __post_init__(self):
        if isinstance(self.grid, dict):
            names = list(self.grid)
            combos = [dict(zip(names, v)) for v in itertools.product(*(self.grid[n] for n in names))]
        else:
            combos = [dict(c) for c in self.grid]
        self.jobs = []
        for c in combos:
            p = {**self.fixed, **c}
            for r in range(int(self.replicas)):
                s = job_seed(self.root_seed, p, r)
                key = hashlib.sha256((self.fn + _canon(p) + f"|{r}|{self.root_seed}").encode()).hexdigest()[:16]
                self.jobs.append(Job(p, r, s, key))

    def __len__(self):
        return len(self.jobs)

    def path(self, i: int) -> Path | None:
        return None if self.cache is None else Path(self.cache) / f"{self.jobs[i].key}.pkl"

    def done(self) -> list:
        """Indices of the jobs whose result file exists."""
        return [i for i in range(len(self)) if self.path(i) is not None and self.path(i).exists()]

    def run(self, backend: str = "serial", workers: int | None = None, threads: int | None = 1,
            progress: bool = False) -> list:
        """Run every job that has no cached result and return all results
        in grid order. ``backend``: ``"serial"`` or ``"process"`` (a fork /
        spawn pool of ``workers`` processes, default all cores);
        ``threads``: BLAS threads per worker. ``self.seconds`` holds each
        job's run time (None when it came from the cache)."""
        todo = [i for i in range(len(self)) if not (self.path(i) and self.path(i).exists())]
        res, sec = [None] * len(self), [None] * len(self)
        args = [(self.fn, self.jobs[i].params, self.jobs[i].seed, self.seed_arg,
                 None if self.path(i) is None else str(self.path(i)), threads) for i in todo]
        t0 = time.time()
        if backend == "process" and len(todo) > 1:
            import multiprocessing as mp
            ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
            with ctx.Pool(int(workers or os.cpu_count() or 1)) as pool:
                for j, (r, dt) in zip(todo, pool.imap(_proc_job, args)):
                    res[j], sec[j] = r, dt
                    if progress:
                        print(f"job {j + 1}/{len(self)} {dt:.1f} s", flush=True)
        elif backend in ("serial", "process"):
            for j, a in zip(todo, args):
                res[j], sec[j] = _proc_job(a)
                if progress:
                    print(f"job {j + 1}/{len(self)} {sec[j]:.1f} s", flush=True)
        else:
            raise ValueError("backend: 'serial' or 'process' (clusters: write_slurm + collect)")
        for i in range(len(self)):
            if res[i] is None and i not in todo:
                res[i] = self._load(i)
        self.seconds = sec
        self.wall = time.time() - t0
        return res

    def _load(self, i):
        return pickle.loads(self.path(i).read_bytes())["result"]

    def collect(self, missing: str = "raise") -> list:
        """Results of all jobs from the cache (after a cluster run);
        ``missing="none"`` puts None for jobs not done yet."""
        out = []
        for i in range(len(self)):
            p = self.path(i)
            if p is None or not p.exists():
                if missing == "raise":
                    raise FileNotFoundError(f"job {i} ({self.jobs[i].params}) has no result yet")
                out.append(None)
            else:
                out.append(self._load(i))
        return out

    # -- clusters ----------------------------------------------------------
    def to_json(self) -> dict:
        return dict(fn=self.fn, grid=self.grid, replicas=self.replicas, root_seed=self.root_seed,
                    seed_arg=self.seed_arg, fixed=self.fixed, cache=self.cache)

    @classmethod
    def from_json(cls, d: dict) -> "Campaign":
        return cls(**d)

    def write_slurm(self, directory: str, partition: str | None = None, time_limit: str = "02:00:00",
                    cpus: int = 1, mem: str = "4G", python: str = "python", max_parallel: int | None = None,
                    extra: str = "") -> Path:
        """Write ``campaign.json`` and a SLURM job-array script
        ``campaign.sbatch`` to ``directory`` (the cache defaults to
        ``directory/results``). Submit with ``sbatch campaign.sbatch``; each
        array task runs one job and writes its result file; :meth:`collect`
        gathers them. Jobs already done are skipped."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if self.cache is None:
            self.cache = str(d / "results")
        (d / "campaign.json").write_text(json.dumps(self.to_json(), indent=1, default=str), encoding="utf-8")
        n = len(self) - 1
        arr = f"0-{n}" + (f"%{int(max_parallel)}" if max_parallel else "")
        lines = ["#!/bin/bash", f"#SBATCH --job-name=propagon-{Path(directory).name}", f"#SBATCH --array={arr}",
                 f"#SBATCH --cpus-per-task={int(cpus)}", f"#SBATCH --mem={mem}", f"#SBATCH --time={time_limit}",
                 f"#SBATCH --output={d.resolve()}/logs/%A_%a.out"]
        if partition:
            lines.append(f"#SBATCH --partition={partition}")
        if extra:
            lines.append(extra)
        lines += ["", f"mkdir -p {d.resolve()}/logs", f"export OPENBLAS_NUM_THREADS={int(cpus)}",
                  f"{python} -m propagon.system.run_job run {d.resolve()}/campaign.json $SLURM_ARRAY_TASK_ID", ""]
        p = d / "campaign.sbatch"
        p.write_text("\n".join(lines), encoding="utf-8")
        return p


def run_job_file(manifest: str, index: int, force: bool = False):
    """Run job ``index`` of the campaign in ``manifest`` (campaign.json) and
    write its result file (what one SLURM array task does)."""
    c = Campaign.from_json(json.loads(Path(manifest).read_text(encoding="utf-8")))
    i = int(index)
    p = c.path(i)
    if p is not None and p.exists() and not force:
        return None
    j = c.jobs[i]
    res, dt = _proc_job((c.fn, j.params, j.seed, c.seed_arg, None if p is None else str(p), None))
    return res


def _main(argv):
    if len(argv) >= 3 and argv[0] == "run":
        run_job_file(argv[1], int(argv[2]), force="--force" in argv)
        return 0
    if len(argv) >= 2 and argv[0] == "status":
        c = Campaign.from_json(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        print(f"{len(c.done())} of {len(c)} jobs done")
        return 0
    print(__doc__)
    return 2

