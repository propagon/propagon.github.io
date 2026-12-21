"""Interleavers: random, row-column and the LTE turbo (QPP) interleaver.

* :class:`Interleaver` - a fixed permutation applied on one axis, with its inverse;
* :func:`random_interleaver` - a seeded uniform random permutation (optionally a new one for
  every block, see :func:`random_permutations`);
* :func:`row_column_interleaver` - write row by row into a table with ``depth`` columns, read
  column by column (the classic block interleaver);
* :func:`qpp_interleaver` - the quadratic permutation polynomial interleaver of the LTE turbo
  code, ``Pi(i) = (f1 i + f2 i^2) mod K``, with f1, f2 from 3GPP TS 36.212 V19.3.0
  Table 5.1.3-3 (188 block sizes, K = 40 ... 6144).

A permutation ``perm`` maps input to output as ``out[..., i] = x[..., perm[i]]``: the
interleaved sequence reads the input at ``perm``.  :meth:`Interleaver.deinterleave` undoes it
exactly, also for LLRs.
"""
from dataclasses import dataclass

import numpy as np

from .tables import lte_coding_tables


@dataclass(frozen=True, eq=False)
class Interleaver:
    """A fixed permutation ``perm`` of length ``n``: ``interleave(x)[..., i] = x[..., perm[i]]``."""

    perm: np.ndarray

    @property
    def n(self) -> int:
        return int(self.perm.size)

    @property
    def inverse(self) -> np.ndarray:
        inv = np.empty_like(self.perm)
        inv[self.perm] = np.arange(self.perm.size)
        return inv

    def interleave(self, x, axis: int = -1):
        return np.take(np.asarray(x), self.perm, axis=axis)

    def deinterleave(self, x, axis: int = -1):
        return np.take(np.asarray(x), self.inverse, axis=axis)

    __call__ = interleave


def random_interleaver(n: int, seed: int = 0) -> Interleaver:
    """Uniform random permutation of length ``n`` from ``numpy.random.default_rng(seed)``."""
    return Interleaver(np.random.default_rng(seed).permutation(int(n)))


def random_permutations(n: int, batch: int, rng=None) -> np.ndarray:
    """``batch`` independent random permutations (batch, n): one interleaver per block."""
    rng = np.random.default_rng(rng)
    return np.argsort(rng.random((int(batch), int(n))), axis=1)


def interleave_batch(x, perms):
    """Apply one permutation per block: ``out[b, i] = x[b, perms[b, i]]``."""
    return np.take_along_axis(np.asarray(x), np.asarray(perms), axis=-1)


def deinterleave_batch(x, perms):
    """Inverse of :func:`interleave_batch`."""
    x = np.asarray(x)
    out = np.empty_like(x)
    np.put_along_axis(out, np.asarray(perms), x, axis=-1)
    return out


def row_column_interleaver(n: int, depth: int) -> Interleaver:
    """Write ``n`` symbols row by row into rows of ``depth`` columns, read column by column.

    The last row may be incomplete; its empty cells are skipped when reading.  Neighbouring
    inputs end up about ``ceil(n / depth)`` apart, which spreads burst errors.
    """
    n, depth = int(n), int(depth)
    if n < 1 or depth < 1:
        raise ValueError("n and depth must be positive")
    rows = -(-n // depth)
    idx = np.arange(rows * depth).reshape(rows, depth)
    order = idx.T.ravel()
    return Interleaver(order[order < n])


def qpp_parameters(K: int) -> tuple:
    """(f1, f2) of TS 36.212 Table 5.1.3-3 for turbo block size ``K``."""
    for k, f1, f2 in lte_coding_tables()["turbo_interleaver"]["rows"]:
        if k == int(K):
            return int(f1), int(f2)
    raise ValueError(f"K = {K} is not an LTE turbo block size (TS 36.212 Table 5.1.3-3)")


def lte_turbo_block_sizes() -> np.ndarray:
    """The 188 turbo block sizes K of TS 36.212 Table 5.1.3-3 (40 ... 6144)."""
    return np.array([r[0] for r in lte_coding_tables()["turbo_interleaver"]["rows"]])


def qpp_interleaver(K: int) -> Interleaver:
    """LTE turbo internal interleaver (TS 36.212 5.1.3.2.3): ``c'_i = c_Pi(i)``."""
    f1, f2 = qpp_parameters(K)
    i = np.arange(int(K), dtype=np.int64)
    return Interleaver((f1 * i + f2 * i * i) % int(K))
