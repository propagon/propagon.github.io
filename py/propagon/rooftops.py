"""Waves over the roofs of a town.

A phone in a street rarely sees the mast, and often no single edge sees both: the wave bends over a row of roofs. With
``RayTracer(scene, roof_waves=True)`` such a receiver gets one more path, in the upright plane through both ends::

    paths = pg.RayTracer(scene, roof_waves=True).trace(tx, rx, 3.5e9)
    paths.interactions[0, 0]                                 # [2, 2]: the first and the last edge that the wave touches

Its way is that of a string stretched from the transmitter over all edges to the receiver. Its strength is that of a wave behind
knife edges, one behind the other: those that the string touches and those that reach into the first Fresnel zone below it.
The repeated Kirchhoff integral over the openings above them (Vogler, Radio Sci. 17, 1982; Whitteker, Radio Sci. 25, 1990) is worked out
here (:func:`behind_edges`), not with the rules of thumb that replace many edges by one. Over ``N`` edges of the same height
with equal gaps a level wave keeps ``1 / (N + 1)`` of its field.

The last edge matters most, because a wave that runs level over a roof is short-circuited by its surface. It is the wedge of the ray
tracer with the materials of roof and wall. The edges before it count as thin black screens, as in the model of Walfisch and Bertoni.
A path over one edge alone is that of the ray tracer, and edges below it weaken it by the same calculation.

What it leaves out: the shape of the roofs that a map does not tell (a parapet makes the signal in the street stronger, a gable
weaker), waves that go over some roofs and around others, and reflections in the street after the last roof.
"""
from __future__ import annotations

import numpy as np

from .geometry import SPEED_OF_LIGHT, angles_of, phi_hat, theta_hat

__all__ = ["behind_edges"]

MERGE = 0.5                   # edges closer than this along the way (m) belong to a wall that two houses share: the higher one counts
REACH = 1.0                   # edges count that are at most this many radii of the first Fresnel zone below the string
MOST = 40                     # edges per path at most: the string's own and the nearest below it
CUT = 12.0                    # the integrals end where their integrand is this many nepers below its peak
DEEP = 25.0                   # nepers by which that peak may exceed the result: more would cost its digits


def behind_edges(pieces, turns, k: float, count=None) -> np.ndarray:
    """Field behind black knife edges, one after the other, over that of a wave in empty space.

    ``pieces (M, N + 1)``: metres from the source to the first edge, between the edges and from the last one to
    the receiver. ``turns (M, N)``: angles (radians) by which the way turns down at each edge, negative where it turns
    up because the edge is below the straight way. ``count (M,)``: edges of each row where rows have
    fewer than ``N``. ``k``: wave number (1/m). Returns complex numbers ``(M,)``. Their phase counts from a wave that takes the length of
    a string stretched over the edges.

    The wave above each edge is an integral over the wave above the edge before. Along lines that start at the edges and are turned by
    45 degrees in the complex plane its kernels are bells, and the integrand is largest where these lines cross the string. This tells
    how far each integral has to go and how many nodes it takes for 0.01 dB. Edges so far below the string that they would cost all
    digits are left out."""
    r, th = np.atleast_2d(np.asarray(pieces, float)), np.atleast_2d(np.asarray(turns, float))
    M, N = th.shape
    count = np.full(M, N) if count is None else np.broadcast_to(np.asarray(count, int), (M,))
    out = np.ones(M, complex)
    rows = np.flatnonzero(count > 0)
    if not len(rows):
        return out
    # the edges as points: distance, and height over the straight way for the small angles of the integral
    n, col = count[rows], np.arange(N + 2)
    r = np.where(col[:-1] <= n[:, None], r[rows], 0.0)
    th = np.where(col[:-2] < n[:, None], 2 * np.sin(th[rows] / 2), 0.0)        # 2 sin(t / 2): right for large angles too
    x = np.c_[np.zeros(len(rows)), np.cumsum(r, 1)]
    whole = x[:, -1]
    first = np.sum(th * (whole[:, None] - x[:, 1:-1]), 1) / whole
    y = np.c_[np.zeros(len(rows)), np.cumsum((first[:, None] - np.c_[np.zeros(len(rows)), np.cumsum(th, 1)]) * r, 1)]
    y[col > n[:, None]] = 0.0
    while True:
        below, turn, near = _taut(x, y, n)
        r = np.diff(x, axis=1)
        inv = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0)
        peak = k / 4 * np.sum(np.diff(below, axis=1) ** 2 * inv, 1)            # nepers of the integrand on the string
        deep = np.flatnonzero(peak > DEEP)
        if not len(deep):
            break
        m = np.argmax(below[deep, 1:-1] ** 2 * (inv[deep, :-1] + inv[deep, 1:]), 1) + 1
        keep = col[:-1] + (col[:-1] >= m[:, None])
        x[deep, :-1], y[deep, :-1] = x[deep[:, None], keep], y[deep[:, None], keep]
        n[deep] -= 1
    th = np.diff(y, axis=1) * inv
    th = np.where(col[1:-1] <= n[:, None], th[:, :-1] - th[:, 1:], 0.0)
    s0, below = below[:, 1:-1] / np.sqrt(2), None
    reach = _reach(x, n, turn, near, (CUT + peak) / k)
    lo, size = np.maximum(s0 - reach, 0), s0 + reach - np.maximum(s0 - reach, 0)
    # nodes for the fastest change of the integrand: its bells and the phase along the line
    fast = np.sqrt(2 * (CUT + peak)[:, None] * k * (inv[:, :-1] + inv[:, 1:])) + k * np.abs(th) / np.sqrt(2)
    need = np.max(np.where(col[1:-1] <= n[:, None], fast * size, 0), 1) / 5.5
    need = np.maximum(12, 2 ** (np.ceil(2 * np.log2(np.maximum(need, 1))) / 2)).astype(int)
    for nodes in np.unique(need[n > 0]):
        q, w = np.polynomial.legendre.leggauss(int(nodes))
        these = np.flatnonzero((need == nodes) & (n > 0))
        these = these[np.argsort(-n[these], kind="stable")]
        part = max(1, int(2e6 / nodes ** 2))
        for c in range(0, len(these), part):
            o = these[c:c + part]
            u = _integrals(r[o], th[o], turn[o], s0[o], lo[o], size[o], n[o], peak[o], k, (q + 1) / 2, w / 2 * np.sqrt(k / (2 * np.pi)))
            out[rows[o]] = u * np.sqrt(whole[o]) * np.exp(-2j * peak[o])
    return out


def _taut(x, y, n):
    """The string over the points ``x, y`` (the ends are points 0 and n + 1): how far each point is below it, how much it turns at the
    points that it touches ``(M, N)``, and which points these are."""
    M, N = len(x), x.shape[1] - 2
    row, col = np.arange(M), np.arange(N + 2)
    string, slope, on = np.array(y), np.zeros((M, N + 1)), np.zeros((M, N + 2), bool)
    on[:, 0], at = True, np.zeros(M, int)
    while (at <= n).any():
        x0, y0, go = x[row, at][:, None], y[row, at][:, None], at <= n
        ahead = (col > at[:, None]) & (col <= n[:, None] + 1)
        up = np.where(ahead, y - y0, -np.inf) / np.where(ahead, x - x0, 1.0)
        to = np.where(go, N + 1 - np.argmax(up[:, ::-1], 1), at)               # the farthest of equals
        best = np.where(go, up[row, to], 0.0)[:, None]
        string = np.where((col > at[:, None]) & (col < to[:, None]), y0 + best * (x - x0), string)
        slope = np.where((col[:-1] >= at[:, None]) & (col[:-1] < to[:, None]), best, slope)
        on[row, to], at = True, to
    turn = np.where(on[:, 1:-1] & (col[1:-1] <= n[:, None]), np.maximum(slope[:, :-1] - slope[:, 1:], 0), 0.0)
    return np.where(on | (col > n[:, None]), 0.0, np.maximum(string - y, 0)), turn, on


def _reach(x, n, turn, on, most):
    """How far from the string, along the turned line above each edge, the integrand falls by ``k * most`` nepers at the latest."""
    M, N = turn.shape
    col, t = np.arange(N + 2), turn / np.sqrt(2)
    real, most = col[1:-1] <= n[:, None], most[:, None]
    left, right = np.where(real, x[:, 1:-1], 1.0), np.where(real, x[:, -1:] - x[:, 1:-1], 1.0)
    bend = 1 / left + 1 / right
    reach = 2 * most / (t + np.sqrt(t ** 2 + 2 * bend * most))
    # the string holds its neighbours down, the ends for good
    hold = np.c_[np.full(M, np.inf), t, np.full(M, np.inf)]
    hold[np.arange(M), n + 1] = np.inf
    before = np.maximum.accumulate(np.where(on, col, 0)[:, :-2], 1)
    after = np.minimum.accumulate(np.where(on, col, N + 1)[:, :1:-1], 1)[:, ::-1]
    for side in (before, after):
        away = np.where(real, np.abs(x[:, 1:-1] - np.take_along_axis(x, side, 1)), 1.0)
        pull = np.take_along_axis(hold, side, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.minimum(reach, np.where(2 * most <= pull ** 2 * away, np.sqrt(2 * away * most), most / pull + pull * away / 2))
    return reach


def _integrals(r, th, turn, s0, lo, size, n, peak, k, q, w):
    """The integrals of :func:`behind_edges` for rows with the same number of nodes ``q`` (0 to 1, weights ``w``), those with most edges first."""
    s = lo[:, :1] + size[:, :1] * q
    d = s - s0[:, :1]
    u = np.exp(-k * d ** 2 / (2 * r[:, :1])) / np.sqrt(r[:, :1]) + 0j
    out = np.zeros(len(n), complex)
    for m in range(int(n[0])):
        go = np.searchsorted(-n, -m, side="left")                              # rows that have an edge m
        v = u[:go] * np.exp(-k / np.sqrt(2) * (turn[:go, m, None] + 1j * th[:go, m, None]) * s[:go]) * w * (size[:go, m] / np.sqrt(r[:go, m + 1]))[:, None]
        d, end = d[:go], np.flatnonzero(n[:go] == m + 1)
        out[end] = np.sum(v[end] * np.exp(peak[end, None] - k * d[end] ** 2 / (2 * r[end, m + 1, None])), 1)
        go = np.searchsorted(-n, -(m + 1), side="left")
        if not go:
            break
        s = lo[:go, m + 1, None] + size[:go, m + 1, None] * q
        d1 = s - s0[:go, m + 1, None]
        K = np.exp(-k * (d1[:, :, None] - d[:go, None, :]) ** 2 / (2 * r[:go, m + 1, None, None]))
        u, d = np.matmul(K, v[:go].real[..., None])[..., 0] + 1j * np.matmul(K, v[:go].imag[..., None])[..., 0], d1
    return out


# --------------------------------------------------------------------------- #
# The string over the roofs
# --------------------------------------------------------------------------- #
def _crossings(E, tx, rx, most: int = 4_000_000):
    """Where the edges ``E`` cross the upright plane from ``tx`` to each receiver: receiver, distance from ``tx``, height and
    edge, sorted by receiver and distance."""
    way = E.e * E.length[:, None]
    ids = np.flatnonzero(np.hypot(way[:, 0], way[:, 1]) > 1e-6)                # not the upright ones
    a, way = E.p0[ids] - tx, way[ids]
    b = a + way
    first, last = np.arctan2(a[:, 1], a[:, 0]), np.arctan2(b[:, 1], b[:, 0])
    turn = np.mod(last - first + np.pi, 2 * np.pi) - np.pi
    lo, size = np.where(turn >= 0, first, last), np.abs(turn)
    d = rx[:, :2] - tx[:2]
    D, az = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    order = np.argsort(az, kind="stable")
    ring = np.r_[az[order], az[order] + 2 * np.pi]
    i0 = np.searchsorted(ring, lo - 1e-12)
    n = np.searchsorted(ring, lo + size + 1e-12, side="right") - i0
    near = np.hypot(*(a - np.clip(-np.sum(a[:, :2] * way[:, :2], 1) / np.sum(way[:, :2] ** 2, 1), 0, 1)[:, None] * -way)[:, :2].T)
    n = np.where(near < D.max(initial=0.0), n, 0)                              # edges beyond all receivers
    parts = []
    cut = np.r_[0, np.flatnonzero(np.diff(np.cumsum(n) // most)) + 1, len(n)]
    for c0, c1 in zip(cut[:-1], cut[1:]):
        m = n[c0:c1]
        e = np.repeat(np.arange(c0, c1), m)
        if not len(e):
            continue
        i = order[(np.repeat(i0[c0:c1] - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(len(e))) % len(az)]
        ux, uy = np.cos(az[i]), np.sin(az[i])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (a[e, 1] * ux - a[e, 0] * uy) / (way[e, 0] * uy - way[e, 1] * ux)
        s = (a[e, 0] + t * way[e, 0]) * ux + (a[e, 1] + t * way[e, 1]) * uy
        ok = np.isfinite(t) & (t >= -1e-9) & (t <= 1 + 1e-9) & (s > 1e-3) & (s < D[i] - 1e-3)
        e, i, s, t = e[ok], i[ok], s[ok], t[ok]
        parts.append((i, s, tx[2] + a[e, 2] + t * way[e, 2], ids[e]))
    if not parts:
        return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int), D
    i, s, z, e = (np.concatenate(v) for v in zip(*parts))
    o = np.lexsort((s, i))
    return i[o], s[o], z[o], e[o], D


def _strings(E, tx, rx, longest: float):
    """The string from ``tx`` over the edges to every receiver.

    Returns, for all edges that matter, sorted by receiver and distance: the receiver, distance, height and number of the edge,
    and the wavelength (m) from which on it reaches into the first Fresnel zone, 0 for the edges that the string touches. Waves up to
    ``longest`` metres long are asked for."""
    i, s, z, e, D = _crossings(E, tx, rx)
    # of edges close together the higher one counts
    while len(i):
        close = (np.diff(i) == 0) & (np.diff(s) < MERGE)
        lower = np.r_[close & (z[:-1] < z[1:]), False] | np.r_[False, close & (z[1:] <= z[:-1])]
        if not lower.any():
            break
        i, s, z, e = i[~lower], s[~lower], z[~lower], e[~lower]
    from_ = np.full(len(i), np.inf)
    # from the transmitter always to the steepest edge ahead, until the receiver itself is steeper
    at, up = np.zeros(len(rx)), np.full(len(rx), tx[2])
    left = np.arange(len(i))
    while len(left):
        q = i[left]
        slope = (z[left] - up[q]) / (s[left] - at[q])
        start = np.flatnonzero(np.r_[True, np.diff(q) != 0])
        best, size = np.maximum.reduceat(slope, start), np.diff(np.r_[start, len(q)])
        who = q[start]
        more = best > (rx[who, 2] - up[who]) / (D[who] - at[who])
        top = np.flatnonzero((slope >= np.repeat(best, size)) & np.repeat(more, size))
        top = top[np.r_[np.diff(q[top]) != 0, True]] if len(top) else top      # the farthest of equals
        hit = left[top]
        from_[hit] = 0.0
        at[i[hit]], up[i[hit]] = s[hit], z[hit]
        left = left[np.repeat(more, size)]
        left = left[s[left] > at[i[left]] + 1e-9]
    if not len(i):
        return i, s, z, e, from_
    # the edges below it: first the one that reaches farthest into the zone, then those on both sides of it, and so on
    n, on = np.arange(len(i)), from_ == 0
    prev = np.maximum.accumulate(np.where(on, n, -1))
    prev = np.where(prev >= np.searchsorted(i, i), prev, -1)
    past = np.minimum.accumulate(np.where(on, n, len(n))[::-1])[::-1]
    past = np.where(past < np.searchsorted(i, i, side="right"), past, -1)
    s0, z0 = np.where(prev >= 0, s[prev], 0.0), np.where(prev >= 0, z[prev], tx[2])
    s1, z1 = np.where(past >= 0, s[past], D[i]), np.where(past >= 0, z[past], rx[i, 2])
    c, group = np.flatnonzero(~on & np.isin(i, i[on])), prev + (i + 1) * len(i)
    s0, z0, s1, z1, group = s0[c], z0[c], s1[c], z1[c], group[c]

    def reach():
        below = np.maximum(z0 + (z1 - z0) * (s[c] - s0) / (s1 - s0) - z[c], 0.0)
        return below ** 2 * (s1 - s0) / ((s[c] - s0) * (s1 - s[c])) / REACH ** 2
    known = np.zeros(len(c))
    keep = reach() < 4 * longest                                               # the way over the edges is at most one radius below the string
    while keep.any():
        c, s0, z0, s1, z1, group, known = (v[keep] for v in (c, s0, z0, s1, z1, group, known))
        lam = reach()
        start = np.flatnonzero(np.r_[True, np.diff(group) != 0])
        size = np.diff(np.r_[start, len(c)])
        pick = np.flatnonzero(lam <= np.repeat(np.minimum.reduceat(lam, start), size))
        pick = pick[np.r_[True, np.diff(group[pick]) != 0]]                    # one of each group
        best = np.maximum(lam[pick], known[pick])
        good = best < longest
        from_[c[pick[good]]] = np.maximum(best[good], 1e-12)
        sp, zp = np.repeat(s[c[pick]], size), np.repeat(z[c[pick]], size)
        after = s[c] > sp
        s0, z0, s1, z1 = np.where(after, sp, s0), np.where(after, zp, z0), np.where(after, s1, sp), np.where(after, z1, zp)
        known, group = np.repeat(best, size), 2 * np.repeat(np.arange(len(start)), size) + after
        keep = np.repeat(good, size)
        keep[pick] = False
    keep = from_ < longest
    return i[keep], s[keep], z[keep], e[keep], from_[keep]


def _field(i, s, z, tx, rx, k):
    """Field behind the edges (sorted by receiver and distance) for every receiver that has some, over that in empty
    space along the string, and the length of the way over them."""
    who, start, n = np.unique(i, return_index=True, return_counts=True)
    N = int(n.max(initial=0))
    slot = np.arange(len(i)) - np.repeat(start, n)
    S, Z = np.zeros((len(who), N + 2)), np.zeros((len(who), N + 2))
    row = np.repeat(np.arange(len(who)), n)
    S[row, slot + 1], Z[row, slot + 1] = s, z
    Z[:, 0] = tx[2]
    end = (np.arange(len(who)), n + 1)
    S[end], Z[end] = np.hypot(rx[who, 0] - tx[0], rx[who, 1] - tx[1]), rx[who, 2]
    ds, dz = np.diff(S, axis=1), np.diff(Z, axis=1)
    slope = np.arctan2(dz, np.where(ds > 0, ds, 1.0))
    turns = np.where(np.arange(N) < n[:, None], slope[:, :-1] - slope[:, 1:], 0.0)
    pieces = np.where(np.arange(N + 1) <= n[:, None], np.hypot(ds, dz), 1.0)
    return who, behind_edges(pieces, turns, k, n)


def _rows(r, keep):
    """The rows ``keep`` of a path record."""
    return {k: v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v for k, v in r.items()}


def _last_wedge(rt, before, at, rx, edge, length, fc):
    """Amplitudes ``(M, 2, 2)`` of waves that come from ``before`` over the edges ``edge`` at the points ``at`` to ``rx``, after a way of
    ``length`` in all, divided by the field behind a black edge in the same place.

    Of all roofs the last one matters most: a wave that runs level over it is short-circuited by its surface. So this edge is the
    tracer's own wedge, with the materials of roof and wall."""
    E = rt.edges
    ki, ko = at - before, rx - at
    s = np.linalg.norm(ko, axis=1)
    ki, ko = ki / np.linalg.norm(ki, axis=1)[:, None], ko / s[:, None]
    sp = length - s
    black = behind_edges(np.c_[sp, s], (np.arcsin(np.clip(ki[:, 2], -1, 1)) - np.arcsin(np.clip(ko[:, 2], -1, 1)))[:, None], 2 * np.pi * fc / SPEED_OF_LIGHT)

    def angle(v):
        return np.mod(np.arctan2(np.sum(v * E.n0[edge], 1), np.sum(v * E.t0[edge], 1)), 2 * np.pi)
    lim = E.n[edge] * np.pi
    from_, to = np.clip(angle(-ki), 0, lim), np.clip(angle(ko), 0, lim)
    th, ph = angles_of(ki)
    M = rt._utd_field(np.stack([theta_hat(th, ph), phi_hat(ph)], -1), ki, ko, edge, to, from_, sp, s, fc)
    th, ph = angles_of(-ko)
    return np.einsum("sri,sic->src", np.stack([theta_hat(th, ph), phi_hat(ph)], 1), M) / black[:, None, None]


def over_roofs(rt, tx, rx, fc, recs) -> list:
    """The path records of a :class:`~propagon.raytrace.RayTracer` with the waves over two or more edges, and with the paths over
    one edge weakened by the edges below them."""
    from .raytrace import INTER_DIFFRACTION, KIND_DIFFRACTION
    E = rt.edges
    if not len(E.length) or not len(rx):
        return recs
    N, k, lam = len(rx), 2 * np.pi * fc / SPEED_OF_LIGHT, SPEED_OF_LIGHT / fc
    i, s, z, e, longest = rt._keep("string", lambda *a: _strings(E, *a), tx, rx, 4.0 ** np.ceil(np.log(lam) / np.log(4)))
    if not len(i):
        return recs
    on, use = longest == 0, longest < lam
    touched = np.bincount(i[on], minlength=N)
    if (np.bincount(i[use], minlength=N) > MOST).any():
        o = np.lexsort((longest, i))
        rank = np.empty(len(i), int)
        rank[o] = np.arange(len(i)) - np.searchsorted(i, i[o])
        use &= rank < MOST
    field = np.ones(N, complex)
    who, f = _field(i[use], s[use], z[use], tx, rx, k)
    field[who] = f
    # one edge: the tracer has the path, with its wedge
    lone = on & (touched[i] == 1) & (np.bincount(i[use], minlength=N)[i] > 1)
    share, edge = np.ones(N, complex), np.full(N, -1)
    if lone.any():
        who, f = _field(i[lone], s[lone], z[lone], tx, rx, k)
        share[who], edge[i[lone]] = field[who] / f, rt._edge_ids()[e[lone]]
    several = touched >= 2
    if lone.any() or several.any():
        out = []
        for r in recs:
            if r is not None and len(r["rx"]) and r["kind"][0] == KIND_DIFFRACTION and r["points"].shape[1] == 1:
                ids = rt._edge_ids()[r["faces"][:, 0]]
                r = {**r, "a": r["a"] * np.where(ids == edge[r["rx"]], share[r["rx"]], 1.0)[:, None, None]}
                if several[r["rx"]].any():                                     # the mast level with the roofs: that path only grazes the other edges
                    pairs = lambda a, b: a * (int(ids.max()) + 1) + b           # noqa: E731
                    known = on & (rt._edge_ids()[e] <= ids.max())
                    r = _rows(r, ~(several[r["rx"]] & np.isin(pairs(r["rx"], ids), pairs(i[known], rt._edge_ids()[e[known]]))))
            out.append(r)
        recs = out
    # two or more: a path of its own
    on &= touched[i] >= 2
    i, s, z, e = i[on], s[on], z[on], e[on]
    if not len(i):
        return recs
    d = rx[i, :2] - tx[:2]
    P = np.c_[tx[:2] + d * (s / np.hypot(d[:, 0], d[:, 1]))[:, None], z]
    start = np.r_[True, np.diff(i) != 0]
    end = np.r_[start[1:], True]
    lift = np.array([0.0, 0.0, 0.02])
    a = np.r_[np.where(start[:, None], tx, np.roll(P, 1, 0) + lift), P[end] + lift]
    b = np.r_[P + lift, rx[i[end]]]
    free = np.ones(N, bool)
    free[np.r_[i, i[end]][rt._blocked(a, b)]] = False
    pieces = np.r_[np.linalg.norm(P - np.where(start[:, None], tx, np.roll(P, 1, 0)), axis=1), np.linalg.norm(rx[i[end]] - P[end], axis=1)]
    length = np.bincount(np.r_[i, i[end]], weights=pieces, minlength=N)
    first, before, last = P[start], P[np.flatnonzero(end) - 1], P[end]
    who = i[start]
    ok = free[who]
    first, last, who, ids = first[ok], last[ok], who[ok], np.c_[e[start], e[end]][ok]
    if not len(who):
        return recs
    go, come = first - tx, last - rx[who]
    A = _last_wedge(rt, before[ok], last, rx[who], ids[:, 1], length[who], fc)
    A *= field[who][:, None, None]
    recs.append(dict(rx=who, a=A, delay=length[who] / SPEED_OF_LIGHT, dod=go / np.linalg.norm(go, axis=1)[:, None],
                     doa=come / np.linalg.norm(come, axis=1)[:, None], kind=np.full(len(who), KIND_DIFFRACTION),
                     order=np.full(len(who), 2), points=np.stack([first, last], 1), faces=ids,
                     inter=np.full((len(who), 2), INTER_DIFFRACTION)))
    return recs
