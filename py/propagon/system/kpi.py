"""System-level KPIs (Propagon System module 4).

:func:`kpis` turns one or more :class:`SimulationResult` objects (drops of
one network and one link direction) into a :class:`KPIReport` with the
metrics of the 3GPP and ITU-R evaluation methodologies:

* Full buffer, TR 36.814 V9.2.0 Annex A.2.1.4: mean, median and 5 % worst
  user throughput and their CDF.
* Report ITU-R M.2410-0 Sec. 4.3 to 4.6 with the procedures of Report
  ITU-R M.2412-0 Sec. 7.1.1, 7.1.2, 7.2.3 and 7.2.4: average spectral
  efficiency SE_avg = sum_i R_i(T) / (T W M), summed over the drops (eq. 5);
  the 5th percentile of the normalized user throughput
  r_i = R_i(T_i) / (T_i W), with T_i the user's active session time (eq. 4);
  the user experienced data rate W SE_user (eq. 3) and the area traffic
  capacity rho W SE_avg (eq. 6).
* Non-full-buffer traffic, TR 36.814 Annex A.2.1.3.2 and A.2.1.3.3: user
  (perceived) throughput of every file = file size / time from its arrival
  in the transmit buffer until its last bit is delivered; served cell
  throughput; normalized and harmonic-mean normalized cell throughput (NCT,
  HM-NCT) against full-buffer runs; resource utilization (used PRBs over
  available PRBs). A dropped file has zero throughput and its data is not
  counted as served. Users whose MAC error rate (transport blocks still
  lost after the last HARQ transmission) exceeds 3 % are counted.
* XR, TR 38.838 V17.0.0 Clauses 5.1.1.3, 5.1.1.4 and 7.2: the delay of a
  packet runs from its arrival at the gNB to its successful delivery, and a
  packet later than its delay budget (PDB) is a failure; a UE is satisfied
  when more than X % of its packets (99 % by default, Table 5.1.1.4-1) arrive
  within the PDB; :func:`xr_capacity` gives the largest number of UEs per
  cell with at least Y % (90 %) of the UEs satisfied (Clause 7.2.2).

Propagon's choices where the sources leave room: packets whose delay budget
would end after the simulated time are not judged; files still in transfer
at the end of a run count in the served throughput with the bits already
delivered but have no per-file throughput or delay (so a run should be long
compared with the transfer times); the active session time of a user with
bursty traffic is the union of its packets' intervals from arrival to
delivery (or to the drop, or to the end of the run).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["IMT2020", "KPIReport", "kpis", "xr_capacity", "harmonic_mean_cell_throughput", "run_drops"]

#: IMT-2020 minimum requirements from Report ITU-R M.2410-0 (11/2017):
#: Table 1 (5th percentile user spectral efficiency, bit/s/Hz), Table 2
#: (average spectral efficiency, bit/s/Hz/TRxP), Sec. 4.3 (user experienced
#: data rate in Dense Urban-eMBB, bit/s) and Sec. 4.6 (downlink area traffic
#: capacity in Indoor Hotspot-eMBB, bit/s/m^2).
IMT2020 = {
    "InH-eMBB": dict(se_user_p5=dict(DL=0.3, UL=0.21), se_avg=dict(DL=9.0, UL=6.75),
                     area_traffic_capacity=dict(DL=10e6)),
    "DenseUrban-eMBB": dict(se_user_p5=dict(DL=0.225, UL=0.15), se_avg=dict(DL=7.8, UL=5.4),
                            user_experienced_rate=dict(DL=100e6, UL=50e6)),
    "Rural-eMBB": dict(se_user_p5=dict(DL=0.12, UL=0.045), se_avg=dict(DL=3.3, UL=1.6)),
}


def _quantiles(v, q):
    """Linear-interpolation quantiles that keep +inf entries (failed packets)
    as +inf instead of producing NaN."""
    v = np.sort(np.asarray(v, float))
    q = np.atleast_1d(np.asarray(q, float))
    if not v.size:
        return np.full(q.shape, np.nan)
    pos = q * (v.size - 1)
    lo = np.floor(pos).astype(int)
    hi = np.ceil(pos).astype(int)
    a, b = v[lo], v[hi]
    with np.errstate(invalid="ignore"):
        out = a + (b - a) * (pos - lo)
    return np.where(np.isfinite(b), out, np.inf)


def _pct(x, q):
    return float(_quantiles(x, q / 100.0)[0])


def _r(v, nd=4):
    if v is None:
        return None
    v = float(v)
    return None if not np.isfinite(v) else round(v, nd)


def _union_length(starts, ends) -> float:
    """Total length of the union of the intervals [starts, ends]."""
    if not len(starts):
        return 0.0
    o = np.argsort(starts, kind="stable")
    total, cs, ce = 0.0, float(starts[o[0]]), float(ends[o[0]])
    for s, e in zip(np.asarray(starts)[o[1:]], np.asarray(ends)[o[1:]]):
        if s > ce:
            total += ce - cs
            cs, ce = float(s), float(e)
        else:
            ce = max(ce, float(e))
    return total + ce - cs


@dataclass
class KPIReport:
    """KPIs of one or more drops (see the module docstring for the
    definitions). Per-user arrays pool the users of all drops."""
    direction: str
    drops: int
    n_users: int
    n_cells: int
    bandwidth_hz: float
    duration_s: float
    full_buffer: bool
    user_throughput_bps: np.ndarray
    normalized_throughput: np.ndarray
    served_cell_throughput_bps: float
    se_avg: float
    resource_utilization: float
    initial_bler: float
    mac_error_rate: float
    user_mac_error: np.ndarray
    sinr_db: np.ndarray
    upt_bps: np.ndarray | None = None
    upt_user_bps: np.ndarray | None = None
    files: dict | None = None
    delay_s: np.ndarray | None = None
    xr_success: np.ndarray | None = None
    xr_x: float = 0.99
    nct: float | None = None
    hm_nct: float | None = None
    _parts: list = field(default_factory=list, repr=False, compare=False)
    _head: dict = field(default_factory=dict, repr=False, compare=False)

    # ---- derived ------------------------------------------------------ #
    @property
    def se_user_p5(self) -> float:
        """5th percentile user spectral efficiency (bit/s/Hz), M.2410-0 eq. 4."""
        return _pct(self.normalized_throughput, 5)

    @property
    def user_experienced_rate_bps(self) -> float:
        """User experienced data rate W x SE_user (M.2410-0 eq. 3)."""
        return self.bandwidth_hz * self.se_user_p5

    def area_traffic_capacity(self, trxp_per_m2: float) -> float:
        """C_area = rho W SE_avg (bit/s/m^2, M.2410-0 eq. 6) for a TRxP
        density ``trxp_per_m2``."""
        return float(trxp_per_m2) * self.bandwidth_hz * self.se_avg

    @property
    def satisfied_ues(self) -> float | None:
        """Share of XR UEs with more than ``xr_x`` of their packets within the
        PDB (TR 38.838 Clause 7.2.1)."""
        if self.xr_success is None or not len(self.xr_success):
            return None
        return float(np.mean(self.xr_success > self.xr_x))

    @property
    def users_mac_error_above_3pct(self) -> float:
        e = self.user_mac_error[np.isfinite(self.user_mac_error)]
        return float(np.mean(e > 0.03)) if e.size else 0.0

    def cdf(self, which: str = "user_throughput", n: int = 100):
        """(x, y) of an empirical CDF: ``"user_throughput"`` (bit/s),
        ``"normalized_throughput"`` (bit/s/Hz), ``"sinr"`` (dB), ``"upt"``
        (bit/s), ``"delay"`` (s; failed packets keep the CDF below 1) or
        ``"xr_success"``."""
        v = {"user_throughput": self.user_throughput_bps, "normalized_throughput": self.normalized_throughput,
             "sinr": self.sinr_db, "upt": self.upt_bps, "delay": self.delay_s,
             "xr_success": self.xr_success}[which]
        if v is None or not len(v):
            return np.zeros(0), np.zeros(0)
        q = np.linspace(0.0, 1.0, n)
        x = _quantiles(v, q)
        keep = np.isfinite(x)
        return x[keep], q[keep]

    def compare_imt2020(self, environment: str = "DenseUrban-eMBB") -> dict:
        """This run's spectral efficiencies (and user experienced data rate
        where defined) next to the IMT-2020 minimum requirements of
        Report ITU-R M.2410-0 for ``environment`` (``"InH-eMBB"``,
        ``"DenseUrban-eMBB"``, ``"Rural-eMBB"``). The requirements assume
        the test environment of M.2412-0 (for example its antenna
        configurations), so they apply only to runs set up that way."""
        req = IMT2020[environment]
        d = self.direction
        out = {"environment": environment, "direction": d}
        for key, val in (("se_avg", self.se_avg), ("se_user_p5", self.se_user_p5),
                         ("user_experienced_rate", self.user_experienced_rate_bps)):
            if key in req and d in req[key]:
                out[key] = dict(value=_r(val), requirement=req[key][d], met=bool(val >= req[key][d]))
        return out

    def _values(self) -> dict:
        """The KPIs of :meth:`intervals`, not rounded, by name."""
        mb = {"user_throughput_mbps": self.user_throughput_bps}
        if self.upt_bps is not None:
            mb["upt_mbps"] = self.upt_bps
        out = dict(cell_throughput_mbps=self.served_cell_throughput_bps / 1e6, se_avg=self.se_avg, se_user_p5=self.se_user_p5,
                   user_experienced_rate_mbps=self.user_experienced_rate_bps / 1e6)
        for name, v in mb.items():
            out[f"{name}.mean"] = float(np.mean(v)) / 1e6 if len(v) else math.nan
            out.update({f"{name}.p{q}": _pct(v, q) / 1e6 for q in (5, 50, 95)})
        out.update(resource_utilization=self.resource_utilization, initial_bler=self.initial_bler,
                   mac_error_rate=self.mac_error_rate, users_mac_error_above_3pct=self.users_mac_error_above_3pct)
        out.update({f"sinr_db.p{q}": _pct(self.sinr_db, q) for q in (5, 50, 95)})
        if self.delay_s is not None and len(self.delay_s):
            out.update({f"delay_ms.p{q}": 1e3 * _pct(self.delay_s, q) for q in (50, 95, 99)})
        if self.xr_success is not None and len(self.xr_success):
            out["xr.satisfied_ues"] = self.satisfied_ues
        return out

    def intervals(self, level: float = 0.95) -> dict:
        """Every KPI as an :class:`~propagon.uncertainty.Estimate`: how well these drops pin it down.

        The keys are those of :meth:`summary`, with a point before the entries of a group (``"user_throughput_mbps.p5"``).
        The drops are the independent repeats: the value comes from all of them together, and the width from the spread of
        the KPI between single drops (Student t). The users of one drop share the cells and the interference, thus one drop alone
        gives no interval: ``run_drops(net, n_drops=5)`` or more does. The interval covers the spread between random
        drops, not the error of the models against a real network."""
        from ..uncertainty import _around
        one = [_pool([p], self._head)._values() for p in self._parts]
        share = ("resource_utilization", "initial_bler", "mac_error_rate", "users_mac_error_above_3pct", "xr.satisfied_ues")
        out = {}
        for k, v in self._values().items():
            bounds = (0.0, 1.0) if k in share else (-math.inf if k.startswith("sinr") else 0.0, math.inf)
            out[k] = _around(float(v), [x.get(k, math.nan) for x in one], level, bounds)
        return out

    def summary(self) -> dict:
        ut = self.user_throughput_bps / 1e6
        out = dict(direction=self.direction, drops=self.drops, users=self.n_users, cells=self.n_cells,
                   bandwidth_mhz=self.bandwidth_hz / 1e6, duration_s=_r(self.duration_s),
                   full_buffer=self.full_buffer,
                   cell_throughput_mbps=_r(self.served_cell_throughput_bps / 1e6, 3),
                   se_avg=_r(self.se_avg), se_user_p5=_r(self.se_user_p5),
                   user_experienced_rate_mbps=_r(self.user_experienced_rate_bps / 1e6, 3),
                   user_throughput_mbps=dict(mean=_r(ut.mean() if ut.size else np.nan, 3), p5=_r(_pct(ut, 5), 3),
                                             p50=_r(_pct(ut, 50), 3), p95=_r(_pct(ut, 95), 3)),
                   resource_utilization=_r(self.resource_utilization), initial_bler=_r(self.initial_bler),
                   mac_error_rate=_r(self.mac_error_rate),
                   users_mac_error_above_3pct=_r(self.users_mac_error_above_3pct),
                   sinr_db=dict(p5=_r(_pct(self.sinr_db, 5), 2), p50=_r(_pct(self.sinr_db, 50), 2),
                                p95=_r(_pct(self.sinr_db, 95), 2)))
        if self.upt_bps is not None:
            u = self.upt_bps / 1e6
            out["upt_mbps"] = dict(mean=_r(u.mean() if u.size else np.nan, 3), p5=_r(_pct(u, 5), 3),
                                   p50=_r(_pct(u, 50), 3), p95=_r(_pct(u, 95), 3))
            out["files"] = dict(self.files)
        if self.delay_s is not None and len(self.delay_s):
            d = self.delay_s * 1e3
            out["delay_ms"] = dict(p50=_r(_pct(d, 50), 2), p95=_r(_pct(d, 95), 2), p99=_r(_pct(d, 99), 2))
        if self.xr_success is not None and len(self.xr_success):
            out["xr"] = dict(x=self.xr_x, satisfied_ues=_r(self.satisfied_ues),
                             ues=int(len(self.xr_success)),
                             packets_within_pdb=_r(self.files.get("within_pdb") if self.files else None))
        if self.nct is not None:
            out["nct"] = _r(self.nct)
        if self.hm_nct is not None:
            out["hm_nct"] = _r(self.hm_nct)
        return out

    def table(self) -> str:
        """The main KPIs as aligned text; with two or more drops also their 95 % intervals over the drops."""
        s = self.summary()
        ci = self.intervals() if self.drops > 1 else {}
        shown = {"Served cell throughput": "cell_throughput_mbps", "Average spectral efficiency": "se_avg",
                 "5th percentile user spectral efficiency": "se_user_p5",
                 "User experienced data rate": "user_experienced_rate_mbps", "Resource utilization": "resource_utilization"}
        rows = [("Direction / drops / users / cells", f"{s['direction']} / {s['drops']} / {s['users']} / {s['cells']}"),
                ("Served cell throughput", f"{s['cell_throughput_mbps']} Mbps"),
                ("Average spectral efficiency", f"{s['se_avg']} bit/s/Hz/TRxP"),
                ("5th percentile user spectral efficiency", f"{s['se_user_p5']} bit/s/Hz"),
                ("User experienced data rate", f"{s['user_experienced_rate_mbps']} Mbps"),
                ("Resource utilization", f"{s['resource_utilization']}"),
                ("Initial BLER / MAC error rate", f"{s['initial_bler']} / {s['mac_error_rate']}"),
                ("Users with MAC error rate > 3 %", f"{s['users_mac_error_above_3pct']}"),
                ("Post-receiver SINR 5 % / 50 % / 95 %",
                 " / ".join(str(s["sinr_db"][k]) for k in ("p5", "p50", "p95")) + " dB")]
        if self.full_buffer:
            rows.insert(5, ("User throughput mean / 5 % / 50 % / 95 %",
                            " / ".join(str(s["user_throughput_mbps"][k]) for k in ("mean", "p5", "p50", "p95"))
                            + " Mbps"))
        if "upt_mbps" in s:
            rows.append(("User perceived throughput mean / 5 % / 50 % / 95 %",
                         " / ".join(str(s["upt_mbps"][k]) for k in ("mean", "p5", "p50", "p95")) + " Mbps"))
            f = s["files"]
            rows.append(("Files or packets: total / completed / dropped / unfinished",
                         f"{f['total']} / {f['completed']} / {f['dropped']} / {f['unfinished']}"))
        if "delay_ms" in s:
            rows.append(("Delay 50 % / 95 % / 99 %", " / ".join(str(s["delay_ms"][k]) for k in ("p50", "p95", "p99"))
                         + " ms"))
        if "xr" in s:
            rows.append((f"XR UEs satisfied (> {100 * s['xr']['x']:g} % within PDB)", f"{s['xr']['satisfied_ues']}"))
        if "nct" in s:
            rows.append(("NCT / HM-NCT", f"{s.get('nct')} / {s.get('hm_nct')}"))
        for i, (a, b) in enumerate(rows):
            e = ci.get(shown.get(a))
            if e is not None and e.known:
                rows[i] = (a, f"{b} (95 %: {e.low:.4g} to {e.high:.4g})")
        w = max(len(a) for a, _ in rows)
        return "\n".join(f"{a:<{w}}  {b}" for a, b in rows)


def harmonic_mean_cell_throughput(full_buffer, trim: float = 0.02) -> float:
    """Harmonic mean of the full-buffer cell throughput (bit/s, TR 36.814
    Annex A.2.1.3.2): the average number of full-buffer users per cell over
    the mean of 1 / user throughput, without the ``trim`` share of worst and
    best users. ``full_buffer``: a :class:`KPIReport` or simulation results."""
    rep = full_buffer if isinstance(full_buffer, KPIReport) else kpis(full_buffer)
    tp = np.sort(rep.user_throughput_bps)
    k = int(np.floor(trim * len(tp)))
    tp = tp[k:len(tp) - k] if len(tp) > 2 * k else tp
    if not tp.size or np.any(tp <= 0):
        return 0.0
    per_cell = rep.n_users / (rep.n_cells * rep.drops)
    return float(per_cell / np.mean(1.0 / tp))


def _drop(r) -> dict:
    """What one drop adds to the KPIs: sums and per-user arrays."""
    U = len(r.delivered_bits)
    R = np.asarray(r.delivered_bits, float)
    dur = float(r.duration)
    W = float(r.config.get("bandwidth_hz", np.nan))
    p = dict(duration=dur, tput=R / dur, bits=R.sum(), served=0.0, norm=[], upt=[], upt_user=[], delay=[], success=[],
             ru=float(np.mean(r.prb_use if r.prb_use is not None else r.rbg_use)), tx1=int(r.first_tx.sum()),
             nack1=int(r.first_nack.sum()), tb_ok=0, tb_n=0, mac_user=np.full(U, np.nan), sinr=np.zeros(0), xr=False,
             files=dict(total=0, completed=0, dropped=0, unfinished=0, judged=0, within_pdb=0))
    tb = r.tb
    if len(tb["ue"]):
        ok = np.asarray(tb["ok"], bool)
        n_u = np.bincount(tb["ue"], minlength=U)
        e_u = np.bincount(tb["ue"], weights=~ok, minlength=U)
        p.update(tb_ok=int(ok.sum()), tb_n=int(ok.size), sinr=np.asarray(tb["sinr_db"], float),
                 mac_user=np.where(n_u > 0, e_u / np.maximum(n_u, 1), np.nan))
    pk = r.packets
    if pk is None or not len(pk["t"]):
        p["served"] = R.sum()
        if pk is None:
            p["norm"] = [R / (dur * W)]                       # full buffer: T_i = T
        return p
    t0, bits, pdb = np.asarray(pk["t"]), np.asarray(pk["bits"], float), np.asarray(pk["pdb"], float)
    done, drop = np.asarray(pk["done"], float), np.asarray(pk["dropped"], bool)
    ue = np.asarray(pk["ue"], int)
    acked = np.asarray(pk.get("acked_bits", np.where(np.isfinite(done), bits, 0.0)), float)
    drop_t = np.asarray(pk.get("drop_t", np.where(drop, t0 + pdb, np.nan)), float)
    comp = np.isfinite(done)
    files = p["files"]
    files["total"] = int(len(t0))
    files["completed"] = int(comp.sum())
    files["dropped"] = int(drop.sum())
    files["unfinished"] = int((~comp & ~drop).sum())
    # served data: everything delivered except the bits of dropped files (TR 36.814 A.2.1.3.3)
    p["served"] = float(acked[~drop].sum())
    # per-file user perceived throughput: completed files, and dropped files at zero
    judged_f = comp | drop
    u_f = np.where(comp, bits / np.maximum(done - t0, 1e-12), 0.0)
    p["upt"] = [u_f[judged_f]]
    if judged_f.any():
        n_f = np.bincount(ue[judged_f], minlength=U)
        s_f = np.bincount(ue[judged_f], weights=u_f[judged_f], minlength=U)
        p["upt_user"] = [(s_f / np.maximum(n_f, 1))[n_f > 0]]
    # active session time per user and normalized throughput (M.2412-0 Sec. 7.1.2)
    end = np.where(comp, done, np.where(drop, drop_t, dur))
    for u in np.unique(ue):
        m = ue == u
        Ti = _union_length(t0[m], np.minimum(end[m], dur))
        if Ti > 0:
            p["norm"].append(np.array([R[u] / (Ti * W)]))
    # delays: packets whose budget ends within the run; files without a budget once they are
    # completed or dropped (a file still in transfer at the end has no delay yet)
    fin = np.isfinite(pdb)
    judged = np.where(fin, t0 + pdb <= dur + 1e-9, comp | drop)
    dl = np.where(comp, done - t0, np.inf)
    p["delay"] = [dl[judged]]
    if fin.any():
        p["xr"] = True
        ok_p = comp & (dl <= pdb + 1e-9)
        jj = judged & fin
        files["judged"] = int(jj.sum())
        files["within_pdb"] = int((ok_p & jj).sum())
        n_p = np.bincount(ue[jj], minlength=U)
        s_p = np.bincount(ue[jj], weights=ok_p[jj], minlength=U)
        p["success"] = [(s_p / np.maximum(n_p, 1))[n_p > 0]]
    return p


def _pool(parts, head: dict) -> KPIReport:
    """The report over some drops."""
    def cat(key):
        a = [v for p in parts for v in p[key]]
        return np.concatenate(a) if a else np.zeros(0)
    D, W, M, T = len(parts), head["bandwidth_hz"], head["n_cells"], head["duration_s"]
    total = lambda key: sum(p[key] for p in parts)                             # noqa: E731
    tput = np.concatenate([p["tput"] for p in parts])
    rep = KPIReport(drops=D, n_users=int(tput.size), user_throughput_bps=tput, normalized_throughput=cat("norm"),
                    served_cell_throughput_bps=total("served") / (D * T * M), se_avg=total("bits") / (D * T * W * M),
                    resource_utilization=float(np.mean([p["ru"] for p in parts])),
                    initial_bler=total("nack1") / max(total("tx1"), 1),
                    mac_error_rate=1.0 - total("tb_ok") / max(total("tb_n"), 1),
                    user_mac_error=np.concatenate([p["mac_user"] for p in parts]),
                    sinr_db=np.concatenate([p["sinr"] for p in parts]), **head)
    if not rep.full_buffer:
        rep.upt_bps, rep.upt_user_bps, rep.delay_s = cat("upt"), cat("upt_user"), cat("delay")
        files = {k: sum(p["files"][k] for p in parts) for k in parts[0]["files"]}
        files["within_pdb"] = files["within_pdb"] / files["judged"] if files["judged"] else None
        rep.files = files
        if any(p["xr"] for p in parts):
            rep.xr_success = cat("success")
    rep._parts, rep._head = parts, head
    return rep


def kpis(results, full_buffer=None, xr_x: float = 0.99) -> KPIReport:
    """KPIs of one :class:`SimulationResult` or a list of them (drops of the
    same network and link direction). ``full_buffer``: full-buffer results
    (or their :class:`KPIReport`) of the same network for NCT and HM-NCT;
    ``xr_x``: packet success rate for a satisfied XR UE (TR 38.838 Table
    5.1.1.4-1: 0.99 baseline, 0.95 or 0.9999 optional). With two or more drops
    :meth:`KPIReport.intervals` says how well they pin the KPIs down."""
    rs = [results] if not isinstance(results, (list, tuple)) else list(results)
    if not rs:
        raise ValueError("no results")
    d0 = rs[0].direction
    if any(r.direction != d0 for r in rs):
        raise ValueError("all results must be of one link direction")
    head = dict(direction=d0, bandwidth_hz=float(rs[0].config.get("bandwidth_hz", np.nan)),
                n_cells=int(rs[0].config.get("n_cells", len(rs[0].rbg_use))), duration_s=float(rs[0].duration),
                full_buffer=bool(rs[0].config.get("full_buffer", rs[0].packets is None)), xr_x=float(xr_x))
    rep = _pool([_drop(r) for r in rs], head)
    if full_buffer is not None:
        fb = full_buffer if isinstance(full_buffer, KPIReport) else kpis(full_buffer)
        rep.nct = rep.served_cell_throughput_bps / fb.served_cell_throughput_bps
        hm = harmonic_mean_cell_throughput(fb)
        rep.hm_nct = rep.served_cell_throughput_bps / hm if hm > 0 else None
    return rep


def xr_capacity(ues_per_cell, satisfied, y: float = 0.9) -> float:
    """XR system capacity (TR 38.838 Clause 7.2.2): the largest number of UEs
    per cell with at least ``y`` of the UEs satisfied, interpolated linearly
    between the evaluated loads. ``ues_per_cell`` and ``satisfied`` (shares)
    are the evaluated points. NaN if no load meets ``y``; the largest load if
    all do (the capacity is then at least that)."""
    x = np.asarray(ues_per_cell, float)
    s = np.asarray(satisfied, float)
    o = np.argsort(x)
    x, s = x[o], s[o]
    good = np.flatnonzero(s >= y)
    if not good.size:
        return float("nan")
    i = int(good[-1])
    if i == len(x) - 1:
        return float(x[i])
    x0, x1, s0, s1 = x[i], x[i + 1], s[i], s[i + 1]
    return float(x0 + (s0 - y) / (s0 - s1) * (x1 - x0)) if s0 != s1 else float(x0)


def run_loads(network, loads, n_drops: int = 1, seed: int = 0, budget_kw: dict | None = None,
              **sim_kw) -> dict:
    """Simulate ``network`` at several loads (UEs per cell), for example for
    :func:`xr_capacity`, and return ``{load: [results of the n_drops drops]}``.

    The drops are nested (common random numbers): in drop ``j`` the users of
    every load are the first users of one drop for the heaviest load, in a
    random order, and the link budget uses spatially consistent LOS states and
    shadow fading, so a user keeps its position, LOS state and shadowing at
    every load. The loads then differ in the number of users, not in where
    they happen to be, which removes most of the drop-to-drop noise between
    the points of a capacity curve. The other large-scale parameters, the
    fading and the traffic are drawn per run."""
    from .budget import link_budget
    from .simulation import SystemSimulation
    loads = sorted({int(L) for L in loads})
    if not loads or loads[0] < 1:
        raise ValueError("loads must be positive numbers of UEs per cell")
    bkw = dict(spatial_consistency=True)
    bkw.update(budget_kw or {})
    out = {L: [] for L in loads}
    for j in range(int(n_drops)):
        s = int(seed) + j
        full = network.drop_ues(n=loads[-1] * network.n_cells, seed=s)
        order = np.random.default_rng([s, 7]).permutation(len(full))
        for L in loads:
            ues = full.subset(np.sort(order[:L * network.n_cells]))
            lb = link_budget(network, ues, seed=s, **bkw)
            out[L].append(SystemSimulation(lb, seed=10_000 + s, **sim_kw).run())
    return out


def run_drops(network, n_drops: int = 3, per_cell: int = 10, seed: int = 0, budget_kw: dict | None = None,
              **sim_kw) -> list:
    """Simulate ``n_drops`` independent user drops of ``network`` with
    :class:`SystemSimulation` (``sim_kw`` are its arguments) and return the
    results, ready for :func:`kpis`."""
    from .budget import link_budget
    from .simulation import SystemSimulation
    out = []
    for j in range(int(n_drops)):
        s = int(seed) + j
        ues = network.drop_ues(per_cell=per_cell, seed=s)
        lb = link_budget(network, ues, seed=s, **(budget_kw or {}))
        out.append(SystemSimulation(lb, seed=10_000 + s, **sim_kw).run())
    return out
