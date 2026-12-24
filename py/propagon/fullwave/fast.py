"""Large metal bodies: the same equations as :mod:`~propagon.fullwave.mom`
without the full matrix.

The method of moments stores the interaction of every pair of unknowns. Here
only triangles close to each other are stored. All others interact through a
regular grid: the currents are spread on the grid points around them, a
convolution with the Green's function by FFT gives the potentials on the grid,
and these are interpolated back to the triangles. What the grid says about
close pairs is taken off again. This is the adaptive integral method
(Bleszynski, Bleszynski and Jaroszewicz, Radio Science 31(5), 1996), also known
as precorrected FFT (Phillips and White, IEEE Trans. CAD 16(10), 1997). Memory
grows with the number of unknowns, not with its square, and the system is
solved step by step (GMRES).

>>> car = fw.Model([body, antenna], port)            # 60,000 unknowns
>>> s = car.solve(0.9e9)                             # method="auto": this module above 6,000 unknowns

Needs SciPy, and numba for a tolerable speed: ``pip install propagon[fast]``.
"""
from __future__ import annotations

import warnings

import numpy as np

from .. import rtcore
from . import kernels
from .integrals import inner_near, triangle_points

__all__ = ["FastOperator", "FastFactor", "gmres"]

_MIRROR = np.array([1.0, 1.0, -1.0])


def _need_scipy():
    try:
        import scipy.fft
        import scipy.sparse
        import scipy.spatial
    except ImportError as e:
        raise ImportError("large bodies need SciPy: pip install propagon[fast]") from e
    return scipy


def _workers():
    import os
    return max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


class _Grid:
    """Points of the surface on a regular grid: Lagrange interpolation of order ``p``."""

    def __init__(self, points, h, p, k, dtype):
        sp = _need_scipy()
        self.h, self.p, self.k = h, p, k
        lo = points.min(0) - (p + 1) * h
        self.n = (np.ceil((points.max(0) - lo) / h).astype(int) + p + 2)
        self.M = np.array([sp.fft.next_fast_len(int(2 * m)) for m in self.n])
        self.lo, self.dtype = lo, dtype
        x, y, z = (np.minimum(np.arange(m), m - np.arange(m)) * h for m in self.M)
        sgn = [np.where(np.arange(m) <= m // 2, 1.0, -1.0) for m in self.M]
        R = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None] ** 2)
        R[0, 0, 0] = 1.0
        G = np.exp(-1j * k * R) / (4 * np.pi * R)
        D = -G * (1 + 1j * k * R) / R ** 2                                  # grad G = D (r - r')
        G[0, 0, 0] = D[0, 0, 0] = 0.0                                       # taken off again with the near pairs
        fft = lambda a: sp.fft.fftn(a, workers=_workers()).astype(dtype)    # noqa: E731
        self.G = fft(G)
        self.D = [fft(D * v) for v in ((sgn[0] * x)[:, None, None], (sgn[1] * y)[None, :, None], (sgn[2] * z)[None, None])]
        self._sp = sp

    def locate(self, points):
        """First grid point and weights ``(P, 3, p + 1)`` of every point."""
        s = (points - self.lo) / self.h
        base = np.floor(s).astype(np.int64) - (self.p - 1) // 2
        t = s - base                                                        # between (p - 1) / 2 and (p + 1) / 2
        w = np.ones(t.shape + (self.p + 1,))
        for i in range(self.p + 1):
            for j in range(self.p + 1):
                if i != j:
                    w[..., i] *= (t - j) / (i - j)
        return base, w

    def convolve(self, src, curl):
        """Potentials ``(4, K, nx, ny, nz)`` of the sources ``(4, K, nx, ny, nz)`` (three
        current components and the charge) and, with ``curl``, ``int grad G x J`` ``(3, K, ...)``."""
        fft, w = self._sp.fft, _workers()
        nx, ny, nz = self.n
        Mx, My, Mz = self.M
        a = fft.fft(fft.fft(src, Mz, axis=-1, workers=w), My, axis=-2, workers=w)
        out = np.zeros((7 if curl else 4,) + a.shape[1:], self.dtype)
        step = max(1, int(4e6 // (Mx * Mz * max(1, a.shape[1]))))
        for y in range(0, My, step):                                        # x direction: slab by slab, to save memory
            c = slice(y, y + step)
            f = fft.fft(a[..., c, :], Mx, axis=-3, workers=w)
            g = np.empty((len(out),) + f.shape[1:], self.dtype)
            if kernels.HAVE_NUMBA and rtcore.USE_KERNELS:
                kernels.convolve_x(f, self.G[:, c], *(d[:, c] for d in self.D), g, curl)
            elif curl:
                g[:4] = f * self.G[:, c]
                X, Y, Z = (d[:, c] for d in self.D)
                g[4] = Y * f[2] - Z * f[1]
                g[5] = Z * f[0] - X * f[2]
                g[6] = X * f[1] - Y * f[0]
            else:
                g[:] = f * self.G[:, c]
            out[..., c, :] = fft.ifft(g, axis=-3, workers=w, overwrite_x=True)[..., :nx, :, :]
        out = fft.ifft(out, axis=-2, workers=w, overwrite_x=True)[..., :ny, :]
        return fft.ifft(out, axis=-1, workers=w, overwrite_x=True)[..., :nz]


class FastOperator:
    """The system matrix of one metal surface as a product with vectors.

    ``S``: the surface of :class:`~propagon.fullwave.mom.Model`; ``c (F, 3)``: weight of
    the magnetic part for the current across every edge of every triangle (zero
    on open sheets). ``spacing``:
    grid step in metres; by default the mean edge or a twelfth of the
    wavelength, whichever is shorter. ``order``: interpolation order.
    ``reach``: triangles closer than this many grid steps interact directly."""

    def __init__(self, S, k, c, ground=False, spacing=None, order=3, reach=4.5, eta=376.730313668, single=True):
        sp = _need_scipy()
        self.S, self.k, self.ground, self.eta = S, float(k), ground, eta
        self.c = np.array(np.broadcast_to(np.asarray(c, float), (len(S.f), 3)))
        self.dtype = np.complex64 if single else np.complex128
        lam, F = 2 * np.pi / k, len(S.f)
        h = min(lam / 12, float(S.len.mean())) if spacing is None else float(spacing)
        self.a, _ = triangle_points(S.T, 3)
        pts = self.a.reshape(-1, 3)
        every = np.concatenate([pts, pts * _MIRROR]) if ground else pts
        self.grid = _Grid(every, h, order, self.k, self.dtype)
        self.base, self.w = self.grid.locate(pts)
        if ground:
            self.base2, self.w2 = self.grid.locate(pts * _MIRROR)
        self.curl = bool(np.any(self.c > 0))
        r = np.r_[3 * S.tp + S.lp, (3 * S.tm + S.lm)[S.tm >= 0]]
        col, sgn = np.r_[np.arange(S.N), np.nonzero(S.tm >= 0)[0]], np.r_[np.ones(S.N), -np.ones(int((S.tm >= 0).sum()))]
        self.local = sp.sparse.csr_matrix((sgn, (r, col)), shape=(3 * F, S.N))           # RWG -> functions of the triangles
        self.near = self._near(sp, reach * h)

    # ------------------------------------------------------------ close pairs
    def _pairs(self, sp, reach, mirror):
        cen = self.S.T.mean(1)
        rad = np.linalg.norm(self.S.T - cen[:, None], axis=2).max(1)
        other = cen * _MIRROR if mirror else cen
        r0 = float(np.median(rad))
        d = reach + 2 * r0
        tree = sp.spatial.cKDTree(other)
        lists = tree.query_ball_point(cen, d + np.maximum(rad - r0, 0) + float(rad.max() - r0), workers=_workers())
        n = np.fromiter((len(q) for q in lists), int, len(lists))
        i = np.repeat(np.arange(len(cen)), n)
        j = np.concatenate([np.asarray(q, int) for q in lists]) if n.sum() else np.zeros(0, int)
        dist = np.linalg.norm(cen[i] - other[j], axis=1)
        keep = dist < reach + rad[i] + rad[j]
        i, j, dist = i[keep], j[keep], dist[keep]
        o = np.lexsort((j, i))
        i, j, dist = i[o], j[o], dist[o]
        return i, j, dist < 1.5 * (rad[i] + rad[j])

    def _near(self, sp, reach):
        S, k, F = self.S, self.k, len(self.S.f)
        a7, w7 = triangle_points(S.T, 7)
        total = None
        g = self.grid
        m = int(np.ceil(reach / g.h + 2 * S.len.max() / g.h)) + 2 * g.p + 4     # offsets that can occur between close pairs
        q = np.arange(m) * g.h
        R = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None] ** 2)
        R[0, 0, 0] = 1.0
        tG = np.exp(-1j * k * R) / (4 * np.pi * R)
        tD = -tG * (1 + 1j * k * R) / R ** 2 * g.h
        tG[0, 0, 0] = tD[0, 0, 0] = 0.0
        fast = kernels.HAVE_NUMBA and rtcore.USE_KERNELS
        fill = kernels.near_blocks if fast else _near_blocks
        from .mom import _local_blocks
        for mirror in ((False, True) if self.ground else (False,)):
            i, j, close = self._pairs(sp, reach, mirror)
            TB = S.T * _MIRROR if mirror else S.T
            base2, w2 = (self.base2, self.w2) if mirror else (self.base, self.w)
            sign = -1.0 if mirror else 1.0
            b3 = self.a * _MIRROR if mirror else self.a
            chunk = 400_000 if fast else 4_000
            for s in range(0, len(i), chunk):
                e = slice(s, s + chunk)
                ii, jj, cl = i[e], j[e], close[e]
                B = fill(ii, jj, cl, self.a, b3, S.T, TB, S.len, S.n, self.c, self.base, self.w, base2, w2, tG, tD, k)
                at = np.nonzero(cl)[0]

                def exact(q):
                    p, r = ii[q], jj[q]
                    kind = ("L", "nK") if self.curl else ("L",)
                    h0, h1, hg = inner_near(a7[p], TB[r], S.area[r], k, 7, self.curl)
                    L, K = _local_blocks(a7[p], w7, S.T[p], S.n[p], S.len[p], S.area[p], TB[r][:, None], S.len[r][:, None],
                                         S.area[r][:, None], h0[:, :, None], h1[:, :, None],
                                         hg[:, :, None] if self.curl else None, k, kind)
                    c = self.c[p][:, :, None]
                    B[q] += (1 - c) * L[:, :, 0] - (c * K[:, :, 0] if self.curl else 0)
                if len(at) and fast:
                    kernels.close_blocks(B, at, ii, jj, a7, w7, a7 * _MIRROR if mirror else a7, w7, S.T, TB, S.area, S.len, S.n, self.c, k)
                elif len(at):
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(_workers()) as pool:
                        list(pool.map(exact, [at[u:u + 8000] for u in range(0, len(at), 8000)]))
                lo, hi = int(ii[0]), int(ii[-1]) + 1
                ptr = np.searchsorted(ii, np.arange(lo, hi + 1))
                block = sp.sparse.bsr_matrix((B * (sign * self.eta), jj, ptr), shape=(3 * (hi - lo), 3 * F))
                part = self.local[3 * lo:3 * hi].T.tocsr() @ (block.tocsr() @ self.local)
                part = part.astype(self.dtype)
                total = part if total is None else total + part
        if self.curl:                                                       # the current itself: 0.5 c f_m . f_n
            a, w = triangle_points(S.T, 3)
            b = (a[:, :, None] - S.T[:, None]) * (S.len / (2 * S.area[:, None]))[:, None, :, None]
            G = np.einsum("m,pmic,pmjc,pi->pij", w, b, b, S.area[:, None] * 0.5 * self.eta * self.c, optimize=True)
            D = sp.sparse.bsr_matrix((G, np.arange(F), np.arange(F + 1)), shape=(3 * F, 3 * F))
            total = total + (self.local.T @ (D.tocsr() @ self.local)).astype(self.dtype)
        return total.tocsr()

    # ---------------------------------------------------------------- product
    def __matmul__(self, x):
        """``Z x`` for ``x (N,)`` or ``(N, K)``."""
        x = np.asarray(x)
        one = x.ndim == 1
        X = x[:, None] if one else x
        S, F, K, a = self.S, len(self.S.f), X.shape[1], self.a
        loc = (self.local @ X).reshape(F, 3, K) * (S.len / (2 * S.area[:, None]))[..., None]
        cur, b = loc.sum(1), np.einsum("fik,fic->fck", loc, S.T)            # J = cur r - b
        A3 = S.area[:, None] / 3
        src = np.empty((4, K, 3 * F), self.dtype)                           # times the quadrature weight
        for d in range(3):
            src[d] = ((cur[:, None] * a[:, :, d, None] - b[:, None, d]) * A3[..., None]).reshape(3 * F, K).T
        src[3] = np.repeat(2 * cur * A3, 3, axis=0).T
        g = self.grid
        q = np.zeros((4 * K,) + tuple(g.n), self.dtype)
        put, get = (kernels.spread, kernels.interpolate) if kernels.HAVE_NUMBA and rtcore.USE_KERNELS else (_spread, _interpolate)
        put(q, self.base, self.w, src.reshape(4 * K, -1))
        if self.ground:                                                     # image: -J mirrored, opposite charge
            src *= np.array([-1, -1, 1, -1], self.dtype)[:, None, None]
            put(q, self.base2, self.w2, src.reshape(4 * K, -1))
        u = g.convolve(q.reshape((4, K) + tuple(g.n)), self.curl)
        v = np.empty((len(u) * K, 3 * F), self.dtype)
        get(v, self.base, self.w, u.reshape((-1,) + tuple(g.n)))
        v = v.reshape(len(u), K, F, 3)                                      # potentials at the test points
        # test: l / 2 sum w [ (1 - c)(j k (a - v_i) . A + 2 / (j k) phi) - c ((a - v_i) x n) . H ]
        jk = 1j * self.k

        def tested(W, more=0.0):                                            # sum w (a - v_i) . W
            aW = sum((a[:, :, d, None] * W[d]).sum(1) for d in range(3)) + more
            sW = [W[d].sum(1) for d in range(3)]
            return np.stack([aW - sum(S.T[:, i, d, None] * sW[d] for d in range(3)) for i in range(3)], 1)
        out = tested([np.moveaxis(v[d], 0, -1) * (jk / 3) for d in range(3)], np.moveaxis(v[3], 0, -1).sum(1) * (2 / jk / 3))
        if self.curl:                                                       # (b x n) . H = b . (n x H)
            c = self.c[..., None]
            H, n = [np.moveaxis(v[4 + d], 0, -1) / 3 for d in range(3)], S.n[:, :, None, None]
            out = (1 - c) * out - c * tested([n[:, (d + 1) % 3] * H[(d + 2) % 3] - n[:, (d + 2) % 3] * H[(d + 1) % 3] for d in range(3)])
        out *= 0.5 * self.eta * S.len[..., None]
        y = self.local.T @ out.reshape(3 * F, K) + self.near @ X
        return y[:, 0] if one else y

    @property
    def n(self) -> int:
        return self.S.N

    @property
    def nbytes(self) -> int:
        """Memory of the stored parts."""
        m = self.near
        return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes + self.grid.G.nbytes * (4 if self.curl else 1)

    def preconditioner(self, kind: str = "auto", size: int = 600, overlap: float = 2.0):
        """Approximate inverse from the close interactions: a function of a vector.

        ``"sparse"`` factorizes all of them at once: best for thin sheets, where
        the electric-field equation converges slowly. ``"blocks"`` inverts them
        block by block, which needs little memory: ``size`` unknowns per block, and
        each block also sees the unknowns within ``overlap`` mean edges around it.
        ``"auto"`` factorizes when more than a twentieth of the body is open and
        there are at most 60,000 unknowns."""
        S = self.S
        if kind == "auto":
            sheet = ~S.solid[S.tp] | ((S.tm >= 0) & ~S.solid[S.tm])
            kind = "sparse" if sheet.mean() > 0.05 and self.n <= 60000 else "blocks"
        if kind == "sparse":
            from scipy.sparse.linalg import splu
            lu = splu(self.near.tocsc().astype(np.complex64), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
                      options=dict(SymmetricMode=True))
            return lambda r: lu.solve(r.reshape(len(r), -1).astype(np.complex64)).reshape(r.shape).astype(complex)
        from concurrent.futures import ThreadPoolExecutor
        sp = _need_scipy()
        mid = 0.5 * (S.v[S.edge[:, 0]] + S.v[S.edge[:, 1]])
        parts, stack = [], [np.arange(S.N)]
        while stack:
            i = stack.pop()
            if len(i) <= size:
                parts.append(i)
                continue
            d = int(np.argmax(np.ptp(mid[i], axis=0)))
            o = np.argsort(mid[i, d], kind="stable")
            stack += [i[o[:len(i) // 2]], i[o[len(i) // 2:]]]
        tree = sp.spatial.cKDTree(mid)
        reach = overlap * float(S.len.mean())
        A = self.near

        def one(i):
            j = i
            if overlap > 0:
                near = np.unique(np.concatenate([np.asarray(q, int) for q in tree.query_ball_point(mid[i], reach)]))
                j = np.r_[i, np.setdiff1d(near, i)]
            return j, np.linalg.inv(A[j][:, j].toarray().astype(complex))[:len(i)].astype(self.dtype)
        with ThreadPoolExecutor(_workers()) as pool:
            blocks = list(pool.map(one, parts))

        def apply(r):
            y = np.empty(r.shape, complex)
            for i, (j, P) in zip(parts, blocks):
                y[i] = P @ r[j]
            return y
        return apply


class FastFactor:
    """A :class:`FastOperator` with its preconditioner, used like the factors
    of a stored matrix. ``steps``: iterations of the last call."""

    def __init__(self, surface, k, c, ground, tol, eta, **options):
        self.A = FastOperator(surface, k, c, ground, eta=eta, **options)
        self.P = self.A.preconditioner()
        self.n, self.tol, self.steps = self.A.n, float(tol), 0

    def solve(self, b, batch: int = 8):
        """Solutions for the columns of ``b``. Many columns (a radar picture, for
        example) are first reduced to as many independent ones as the size of
        the body allows."""
        B = np.asarray(b, complex)
        one = B.ndim == 1
        B = B[:, None] if one else B
        size, C = np.linalg.norm(B, axis=0), None
        if B.shape[1] > 2:
            U, s, Vh = np.linalg.svd(B / np.where(size == 0, 1, size), full_matrices=False)
            left = np.sqrt(np.cumsum(s[::-1] ** 2)[::-1])                   # what each cut would leave out
            r = max(1, int(np.sum(left > 0.3 * self.tol)))
            B, C = U[:, :r], (s[:r, None] * Vh[:r]) * size
        X = np.empty_like(B)
        self.steps = 0
        for i in range(0, B.shape[1], batch):
            X[:, i:i + batch], n = gmres(self.A, B[:, i:i + batch], self.P, self.tol)
            self.steps = max(self.steps, n)
        X = X if C is None else X @ C
        return X[:, 0] if one else X


def gmres(A, b, precondition=None, tol: float = 1e-3, restart: int | None = None, max_steps: int = 600, x0=None, callback=None):
    """Solve ``A x = b`` for every column of ``b (N, K)`` at the same time.

    ``precondition(r)`` is an approximate inverse, applied from the right.
    Stops when each residual is below ``tol`` times its right-hand side.
    ``restart``: steps kept in memory (default as many as fit in 1.5 GB, between
    60 and 400). Returns ``x`` and the number of steps."""
    b = np.asarray(b, complex)
    one = b.ndim == 1
    B = b[:, None] if one else b
    P = precondition or (lambda r: r)
    N, K = B.shape
    restart = restart or int(np.clip(1.5e9 / (16 * N * K), 60, 400))
    x = np.zeros((N, K), complex) if x0 is None else np.array(x0, complex).reshape(N, K)
    norm = np.linalg.norm(B, axis=0)
    norm = np.where(norm == 0, 1.0, norm)
    steps = 0
    while True:
        r = B - (A @ x) if steps or x0 is not None else B.copy()
        beta = np.linalg.norm(r, axis=0)
        if np.all(beta <= tol * norm):
            break
        if steps >= max_steps:
            warnings.warn(f"the iterative solver stopped after {steps} steps with a residual of {np.max(beta / norm):.1e}",
                          RuntimeWarning, stacklevel=3)
            break
        m = min(restart, max_steps - steps)
        V = np.zeros((m + 1, N, K), complex)
        H = np.zeros((K, m + 1, m), complex)
        V[0] = r / np.where(beta == 0, 1.0, beta)
        g = np.zeros((K, m + 1), complex)                                   # right-hand side after the rotations
        g[:, 0] = beta
        cs, sn = np.zeros((K, m)), np.zeros((K, m), complex)
        for j in range(m):
            w = A @ P(V[j])
            for _ in range(2):                                              # Gram-Schmidt, twice
                h = np.einsum("ink,nk->ik", V[:j + 1].conj(), w)
                w = w - np.einsum("ink,ik->nk", V[:j + 1], h)
                H[:, :j + 1, j] += h.T
            hn = np.linalg.norm(w, axis=0)
            H[:, j + 1, j] = hn
            V[j + 1] = w / np.where(hn == 0, 1.0, hn)
            for q in range(K):
                for i in range(j):
                    t = cs[q, i] * H[q, i, j] + sn[q, i] * H[q, i + 1, j]
                    H[q, i + 1, j] = -np.conj(sn[q, i]) * H[q, i, j] + cs[q, i] * H[q, i + 1, j]
                    H[q, i, j] = t
                a, c = H[q, j, j], H[q, j + 1, j]
                d = np.hypot(abs(a), abs(c))
                if d == 0:
                    cs[q, j] = 1.0
                    continue
                cs[q, j] = abs(a) / d
                sn[q, j] = (a / abs(a) if a != 0 else 1.0) * np.conj(c) / d
                H[q, j, j] = cs[q, j] * a + sn[q, j] * c
                H[q, j + 1, j] = 0
                g[q, j + 1] = -np.conj(sn[q, j]) * g[q, j]
                g[q, j] = cs[q, j] * g[q, j]
            steps += 1
            left = np.abs(g[:, j + 1]) / norm
            if callback:
                callback(steps, left)
            if np.all(left <= 0.7 * tol):
                break
        n = j + 1
        y = np.stack([np.linalg.solve(H[q, :n, :n], g[q, :n]) for q in range(K)], 1)
        x = x + P(np.einsum("ink,ik->nk", V[:n], y))
        del V
    return (x[:, 0] if one else x), steps


# ----------------------------------------------------------- without numba
def _spread(grid, base, w, src):
    p = w.shape[2]
    _, nx, ny, nz = grid.shape
    for i in range(p):
        for j in range(p):
            wij = w[:, 0, i] * w[:, 1, j]
            for m in range(p):
                at = ((base[:, 0] + i) * ny + base[:, 1] + j) * nz + base[:, 2] + m
                f = wij * w[:, 2, m]
                for c in range(len(grid)):
                    s = src[c] * f
                    grid[c] += (np.bincount(at, s.real, nx * ny * nz) + 1j * np.bincount(at, s.imag, nx * ny * nz)).reshape(nx, ny, nz)


def _interpolate(out, base, w, grid):
    p = w.shape[2]
    out[:] = 0
    for i in range(p):
        for j in range(p):
            wij = w[:, 0, i] * w[:, 1, j]
            for m in range(p):
                out += grid[:, base[:, 0] + i, base[:, 1] + j, base[:, 2] + m] * (wij * w[:, 2, m])


def _near_blocks(ii, jj, close, a, b, TA, TB, ln, nA, c, base, w, base2, w2, tG, tD, k):
    """What :func:`propagon.fullwave.kernels.near_blocks` does, in NumPy."""
    P, p = len(ii), w.shape[2]
    out = np.zeros((P, 3, 3), complex)
    jk = 1j * k
    cc = c[ii]
    for m in range(3):
        for u in range(3):
            q1, q2 = 3 * ii + m, 3 * jj + u
            corr = np.zeros((P, 3, 2 * p - 1))                              # weights of every offset between the two points
            for x in range(p):
                for y in range(p):
                    corr[:, :, x - y + p - 1] += w[q1][:, :, x] * w2[q2][:, :, y]
            off = (base[q1] - base2[q2])[:, :, None] + np.arange(-(p - 1), p)
            X, Y, Z = np.abs(off[:, 0])[:, :, None, None], np.abs(off[:, 1])[:, None, :, None], np.abs(off[:, 2])[:, None, None]
            t = tG[X, Y, Z]
            g = -np.einsum("pxyz,px,py,pz->p", t, corr[:, 0], corr[:, 1], corr[:, 2])
            t = tD[X, Y, Z]
            I = -np.stack([np.einsum("pxyz,px,py,pz->p", t, *(corr[:, d] * (off[:, d] if d == e else 1.0) for d in range(3)))
                           for e in range(3)], -1)
            d = a[ii, m] - b[jj, u]
            R = np.sqrt(np.sum(d * d, 1))
            far = ~close
            R = np.where(R == 0, 1.0, R)
            G = np.where(far, np.exp(-1j * k * R) / (4 * np.pi * R), 0)
            g = g + G
            I = I - (G * (1 + jk * R) / R ** 2)[:, None] * d
            for r in range(3):
                va = a[ii, m] - TA[ii, r]
                vn = np.cross(va, nA[ii])
                for s in range(3):
                    vb = b[jj, u] - TB[jj, s]
                    z = (1 - cc[:, r]) * g * (jk * np.sum(va * vb, 1) + 4 / jk) - cc[:, r] * np.sum(vn * np.cross(I, vb), 1)
                    out[:, r, s] += z * ln[ii, r] * ln[jj, s] / 36
    return out
