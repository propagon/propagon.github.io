"""Moving users in the measurement-based model (:class:`propagon.TCSLModel`).

The published model draws one independent channel per position. This module makes the
channel follow a user, along the lines of arXiv:1908.09762 Sec. III-A:

* shadow fading and the LOS state come from spatially correlated maps, the same maps for
  every user of a base station;
* the track is cut into channel segments of 10 to 15 m. Each segment draws its own
  clusters and lobes, and every subpath then follows the exact geometry: the base station
  is replaced by its mirror image, which gives the delay, the arrival angle and the phase
  at every position, and the mirrored user gives the departure angle. An odd or an even
  number of reflections is drawn per subpath;
* between two segments the clusters are exchanged one at a time.

Propagon's choices, not in the paper: the mirror image is used exactly instead of a linear
update per step, cluster powers follow the excess delay with the decay constant of the
parameter set, clusters are exchanged from the weakest to the strongest with a sin^2/cos^2
ramp, and the direct path is one continuous path through all LOS segments.
"""
from __future__ import annotations

from math import erf, sqrt

import numpy as np

from .geometry import wavelength

C = 299_792_458.0
# Shadow fading correlation distance (LOS, NLOS), TR 38.901 Table 7.5-6
SF_CORR = {"UMi": (10.0, 13.0), "UMa": (37.0, 50.0), "RMa": (37.0, 120.0), "InH": (10.0, 6.0), "InF": (10.0, 10.0)}
# LOS state, TR 38.901 Table 7.6.3.1-2 (InF: 5 m, between its dense and sparse halls)
LOS_CORR = {"UMi": 50.0, "UMa": 50.0, "RMa": 60.0, "InH": 10.0, "InF": 5.0}


def _frame(e1):
    """Right-handed frames ``(P, 3, 3)`` (columns ``e1``, horizontal, up-like)."""
    e1 = e1 / np.linalg.norm(e1, axis=-1, keepdims=True)
    h = np.stack([-e1[:, 1], e1[:, 0], np.zeros(len(e1))], -1)
    n = np.linalg.norm(h, axis=-1, keepdims=True)
    h = np.where(n > 1e-9, h / np.maximum(n, 1e-9), np.array([0.0, 1.0, 0.0]))
    return np.stack([e1, h, np.cross(e1, h)], -1)


class MirrorPaths:
    """Paths that keep their reflecting surfaces while the user moves.

    ``anchor`` is the position at which departure and arrival directions (unit vectors
    pointing away from each terminal) and path ``lengths`` hold; ``odd`` marks paths with
    an odd number of reflections."""

    def __init__(self, bs, anchor, dod, doa, lengths, odd):
        self.bs, self.anchor = np.asarray(bs, float), np.asarray(anchor, float)
        self.source = self.anchor + doa * lengths[:, None]           # image of the base station
        A, B = _frame(doa), _frame(-dod)
        B[:, :, 1] *= np.where(odd, -1.0, 1.0)[:, None]
        self.R = B @ np.swapaxes(A, 1, 2)                              # user motion as the base station sees it
        self.start = dod * lengths[:, None]

    def at(self, pos):
        """``(lengths, dod, doa)`` at positions ``(T, 3)``: shapes ``(T, P)`` and ``(T, P, 3)``."""
        pos = np.asarray(pos, float)
        v = self.source[None] - pos[:, None]
        L = np.linalg.norm(v, axis=-1)
        u = self.start[None] + np.einsum("pij,tj->tpi", self.R, pos - self.anchor)
        return L, u / L[..., None], v / L[..., None]


def _segments(dist, length):
    """Boundaries (m) of segments of nearly ``length`` metres."""
    n = max(1, int(round(dist[-1] / length)))
    return np.linspace(0.0, dist[-1], n + 1)


def _exchange(power, cluster, x, rising, steps):
    """Weight ``(T, P)`` of each path while the clusters are exchanged one at a time in
    ``steps`` steps, the strongest of both segments together in the last one; ``x`` in
    0..1 is the position in the transition."""
    total = np.bincount(cluster, weights=power)
    rank = np.empty(total.size, int)
    rank[np.argsort(total)] = np.arange(steps - total.size, steps)
    y = np.clip(x[:, None] * steps - rank[None], 0.0, 1.0)
    w = np.sin(0.5 * np.pi * y) ** 2
    return (w if rising else 1.0 - w)[:, cluster]


def track_channel(model, tx, rx, fc, segment_length: float = 12.5, transition: float = 0.3,
                  los=None, xpr_db: float | None = None, rng=None):
    """See :meth:`propagon.TCSLModel.channel`."""
    from .hybrid import _ray_matrix
    from .simulation import Channel
    from .tcsl import _dir, ci_path_loss, o2i_loss_db
    if tx.moving:
        raise ValueError("the measurement-based model needs a fixed transmitter")
    if not 10.0 <= segment_length <= 15.0:
        raise ValueError("segments are 10 to 15 m long")
    if not 0.0 < transition <= 0.5:
        raise ValueError("transition is a share of the segment, up to 0.5")
    rng = model.rng if rng is None else np.random.default_rng(rng)
    ta, ra = tx.array.with_fc(fc), rx.array.with_fc(fc)
    bs, ms = np.asarray(tx.position, float), np.asarray(rx.track.positions, float)
    ori, T = np.asarray(rx.track.orientations, float), len(ms)
    s = rx.track.distances
    d = np.maximum(np.linalg.norm(ms - bs, axis=1), 1.0)
    edges = _segments(s, segment_length)
    half = 0.5 * transition * (edges[1] - edges[0])

    def field(name, corr, pos):
        return model.fields.get((tx.key, name), corr)(pos)

    entry = float(o2i_loss_db(fc, model.building, True, rng)) if model.building else 0.0
    if model.atmosphere:
        from .absorption import gaseous_loss_db
        gas = np.asarray(gaseous_loss_db(fc / 1e9, d), float)
    else:
        gas = 0.0

    def loss(state):
        pl, _, sigma = ci_path_loss(d, fc, model.scenario, state, shadow=False, h_bs=model.h_bs)
        return pl + sigma * field(f"SF{int(state)}", SF_CORR[model.scenario][0 if state else 1], ms) + entry + gas

    parts = []
    for k in range(len(edges) - 1):
        first, last = k == 0, k == len(edges) - 2
        lo, hi = (-np.inf if first else edges[k] - half), (np.inf if last else edges[k + 1] + half)
        idx = np.flatnonzero((s >= lo) & (s <= hi))
        if idx.size == 0:                       # snapshots coarser than the segments
            continue
        mid = 0.5 * (edges[k] + edges[k + 1])
        anchor = np.array([np.interp(mid, s, ms[:, i]) for i in range(3)]) if T > 1 else ms[0]
        v = anchor - bs
        L0 = max(float(np.linalg.norm(v)), 1.0)
        if los is None:
            u = 0.5 * (1.0 + erf(float(field("LOS", LOS_CORR[model.scenario], anchor)) / sqrt(2.0)))
            state = bool(u < float(model.los_probability(max(np.hypot(v[0], v[1]), 1e-3), anchor[2])))
        else:
            state = bool(los)
        pl = loss(state)
        c = model.generate(L0, fc, los=state, h_ut=anchor[2], rng=rng, path_loss_db=float(np.interp(mid, s, pl)))
        order = np.argsort(c.delay)
        kept = c.power.sum() * 10 ** (c.pl_db / 10)       # share above the measurement threshold
        P, bear = order.size, np.rad2deg(np.arctan2(v[1], v[0]))
        dod, doa = _dir(bear + c.aod[order], c.eod[order]), _dir(bear + 180 + c.aoa[order], c.eoa[order])
        odd = rng.random(P) < 0.5
        direct = np.zeros(P, bool)
        if state and model.align_los:
            direct[0], odd[0] = True, False
            dod[0], doa[0] = v / np.linalg.norm(v), -v / np.linalg.norm(v)
        cl = c.cluster[order]
        geo = MirrorPaths(bs, anchor, dod, doa, C * c.delay[order], odd)
        L, dod_t, doa_t = geo.at(ms[idx])
        excess = L - d[idx, None] - (C * c.delay[order] - L0)            # change of the excess length
        scale = max(c.params["delay_scale"], 1e-9) * c.params["Gamma"] * 1e-9 * C
        pw = c.power[order] * np.exp(-excess / scale)
        pw *= (kept * 10 ** (-pl[idx] / 10) / pw.sum(1))[:, None]
        ph = rng.uniform(0, 2 * np.pi, (P, 4))
        mats = (np.eye(2)[None] * np.exp(1j * ph)[:, [0, 3], None] if xpr_db is None
                else _ray_matrix(np.ones(P), 10 ** (xpr_db / 10), ph)).astype(complex)
        mats[direct] = np.diag([1.0, -1.0])
        parts.append(dict(k=k, idx=idx, L=L, dod=dod_t, doa=doa_t, pw=pw, total=pw.sum(1), start=c.power[order],
                          mats=mats, direct=direct, cluster=cl, state=state, channel=c))
    count = {q["k"]: int(q["cluster"].max()) + 1 for q in parts}
    for q in parts:
        k, x0 = q["k"], s[q["idx"]]
        q["share"] = np.ones(x0.size)
        for edge, other, rising in ((k, k - 1, True), (k + 1, k + 1, False)):
            if not 0 < edge < len(edges) - 1:
                continue
            x = np.clip((x0 - (edges[edge] - half)) / (2 * half), 0, 1)
            up = np.sin(0.5 * np.pi * x) ** 2
            q["share"] = q["share"] * (up if rising else 1.0 - up)
            q["pw"] = q["pw"] * _exchange(q["start"], q["cluster"], x, rising, max(count[k], count.get(other, 0)))

    # total power: the path loss of the segments, blended across each transition
    have, want = np.zeros(T), np.zeros(T)
    for q in parts:
        have[q["idx"]] += q["pw"].sum(1)
        want[q["idx"]] += q["share"] * q["total"]
    fix = np.sqrt(want / np.maximum(have, 1e-300))

    # columns: the direct path, then the paths of even and of odd segments
    size = [max([int((~q["direct"]).sum()) for q in parts if q["k"] % 2 == r], default=0) for r in (0, 1)]
    e_t = ta.positions_gcs(tx.orientation)
    U, S = len(ra.positions_gcs(ori[0])), len(e_t)
    kw = 2 * np.pi / wavelength(fc)
    coeff = np.zeros((T, U, S, 1 + sum(size)), complex)
    delays = np.repeat((d / C)[:, None], coeff.shape[-1], 1)
    direct_power = np.zeros(T)
    segments = []
    for q in parts:
        idx, D = q["idx"], q["direct"]
        cols = np.zeros(D.size, int)
        cols[~D] = 1 + (q["k"] % 2) * size[0] + np.arange(int((~D).sum()))
        if D.any():
            direct_power[idx] += q["pw"][:, D].sum(1)
        amp = np.sqrt(q["pw"]) * fix[idx, None]
        for j, t in enumerate(idx):
            g = ~D
            coeff[t][..., cols[g]] = _pair(ta, ra, tx.orientation, ori[t], e_t, kw, q["dod"][j, g], q["doa"][j, g],
                                           q["mats"][g], q["L"][j, g]) * amp[j, g]
            delays[t, cols[g]] = q["L"][j, g] / C
        segments.append(dict(start=int(idx[0]), stop=int(idx[-1]) + 1, state="LOS" if q["state"] else "NLOS",
                             weight=q["share"], columns=cols, cluster=q["cluster"], channel=q["channel"], lsp={},
                             scenario=model.scenario))
    for t in np.flatnonzero(direct_power > 0):
        v = ms[t] - bs
        n = np.linalg.norm(v)
        coeff[t][..., :1] = _pair(ta, ra, tx.orientation, ori[t], e_t, kw, v[None] / n, -v[None] / n,
                                  np.diag([1.0 + 0j, -1.0])[None], np.array([n])) * np.sqrt(direct_power[t]) * fix[t]
        delays[t, 0] = n / C
    W_t, W_r = ta.port_weights(), ra.port_weights()
    if W_t is not None:
        coeff = np.einsum("tusp,sb->tubp", coeff, W_t)
    if W_r is not None:
        coeff = np.einsum("tusp,ua->tasp", coeff, W_r)
    return Channel(coeff=coeff, delays=delays, fc=fc, times=rx.track.times, rx_positions=ms, tx_position=bs,
                   state=segments[0]["state"], los=segments[0]["state"] == "LOS", loss_db=-10 * np.log10(want), lsp={},
                   segments=segments, path_info=dict(model="tcsl", direct_power=direct_power * fix ** 2),
                   name="TCSL " + model.scenario)


def _pair(ta, ra, t_ori, r_ori, e_t, kw, dod, doa, mats, length):
    """Coefficients ``(U, S, P)`` of plane waves at both arrays."""
    Ft, Fr = np.stack(ta.field_gcs(dod, t_ori)), np.stack(ra.field_gcs(doa, r_ori))      # (2, P, S), (2, P, U)
    e_r = ra.positions_gcs(r_ori)
    phase = np.exp(1j * kw * ((doa @ e_r.T).T[:, None] + (dod @ e_t.T).T[None] - length))
    return np.einsum("apu,pab,bps->usp", Fr, mats, Ft, optimize=True) * phase
