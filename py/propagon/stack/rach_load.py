"""Many phones on one random access channel: collisions, retries, barring
and delay.

:class:`RachLoad` simulates every phone's random access procedure slot by
slot: preamble choice, detection, limited responses and control channels,
Msg3 and Msg4 with HARQ, timers and backoff. ``RachLoad.study_37868()`` is
the LTE model of the machine-type study TR 37.868 V11.0.0, whose published
results :func:`compare_tr37868` rebuilds; ``RachLoad.nr()`` takes the random
access configuration, TDD pattern and processing times of a 5G cell.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

from .latency import processing_symbols, tdd_masks
from .random_access import PrachOccasions, RaConfig, msg3_offsets
from .tables import l3_tables

__all__ = ["RachLoad", "RachLoadResult", "beta_arrivals", "compare_tr37868"]


def beta_arrivals(n: int, duration: float = 10.0, rng=None, a: float = 3.0, b: float = 4.0) -> np.ndarray:
    """Start times (s) of ``n`` devices that wake up together: Beta(3, 4)
    over ``duration`` (TR 37.868 Clause 6.1.1)."""
    return np.sort(np.random.default_rng(rng).beta(a, b, int(n)) * duration)


@dataclass
class RachLoadResult:
    """Outcome per device: ``start`` of the first attempt (s), ``delay`` until
    Msg4 is received (s, NaN when it failed), preambles ``sent``. Per PRACH
    slot: time ``t``, preambles ``attempts``, ``used`` (chosen by one phone or
    more), ``collided`` (chosen by several) and ``answered``.
    ``opportunities``: preambles offered between the first attempt and the
    last completion; ``collisions`` among them."""
    start: np.ndarray
    delay: np.ndarray
    sent: np.ndarray
    t: np.ndarray
    attempts: np.ndarray
    used: np.ndarray
    collided: np.ndarray
    answered: np.ndarray
    opportunities: int
    barred_s: np.ndarray

    @property
    def success(self) -> float:
        """Share of devices that got through."""
        return float(np.isfinite(self.delay).mean())

    @property
    def collision_probability(self) -> float:
        """Collisions per preamble offered (TR 37.868 Clause 6.3.1)."""
        return float(self.collided.sum() / max(self.opportunities, 1))

    def summary(self) -> dict:
        """The measures of TR 37.868 Clause 6.3.1; the counts of preambles
        and the delays (ms) are over the devices that got through."""
        ok = np.isfinite(self.delay)
        out = dict(devices=len(self.delay), success=self.success, collision_probability=self.collision_probability)
        for name, x in (("preambles", self.sent[ok].astype(float)), ("delay_ms", 1e3 * self.delay[ok])):
            p = np.percentile(x, [10, 90]) if ok.any() else [math.nan] * 2
            out[name] = dict(mean=float(x.mean()) if ok.any() else math.nan, p10=float(p[0]), p90=float(p[1]))
        return out


@dataclass
class RachLoad:
    """The random access channel of a cell and its limits, in slots.

    ``slot_s``; ``dl`` / ``ul``: slots of a period that can carry responses
    and Msg4 / Msg3; ``prach``: PRACH occasions per slot of a period of
    ``len(prach)`` slots; ``preambles`` per occasion; ``max_transmissions``;
    ``detection``: probability that a preamble which nobody else chose is
    detected at its i-th transmission (a function of i, or a number);
    ``response_wait``: slots from the PRACH slot to the first response slot,
    ``window``: response window; ``grants``: phones per response;
    ``pdcch``: control channels per slot for responses and Msg4 (None: no
    limit); ``msg3_wait``: slots from the response to Msg3, ``msg4_wait``:
    from Msg3 to Msg4; ``contention_timer`` (slots); ``backoff`` (s);
    ``harq_error``, ``harq_max``, ``harq_rtt`` (slots): HARQ of Msg3 and
    Msg4; ``collision``: ``"no response"`` (the network cannot decode a
    preamble sent twice, TR 37.868) or ``"msg3"`` (it answers, and the Msg3
    of the phones collide); ``barring``: (factor, time in s) of unified
    access control: a phone starts with probability ``factor``, else it
    waits 0.7 to 1.3 times the barring time and tries again (TS 38.331
    Clause 5.3.14.5)."""
    slot_s: float
    dl: np.ndarray
    ul: np.ndarray
    prach: np.ndarray
    preambles: int = 54
    max_transmissions: int = 10
    detection: object = field(default=lambda i: 1.0 - np.exp(-i))
    response_wait: int = 3
    window: int = 5
    grants: int = 3
    pdcch: int | None = 4
    msg3_wait: object = 6
    msg4_wait: int = 5
    contention_timer: int = 48
    backoff: float = 0.020
    harq_error: float = 0.1
    harq_max: int = 5
    harq_rtt: int = 8
    collision: str = "no response"
    barring: tuple | None = None

    @classmethod
    def study_37868(cls, duplex: str = "fdd", **kw) -> "RachLoad":
        """The LTE cell of TR 37.868 Tables 6.2.2.1.1 (``"fdd"``) and
        6.2.2.1.2 (``"tdd"``, uplink-downlink configuration 1), with the
        processing times of TR 36.912."""
        d = l3_tables()["rach_study"][duplex]
        p, s, f = d["parameters"], d["steps_ms"], d["frame"]
        prach = np.zeros(10, int)
        prach[d["prach_subframes"]] = 1
        par = dict(slot_s=1e-3, dl=np.array([c in "DSF" for c in f]), ul=np.array([c in "UF" for c in f]), prach=prach,
                   preambles=p["Total number of preambles"],
                   max_transmissions=p["Maximum number of preamble transmission"],
                   response_wait=s["2"] + s["3-4"] - 1, window=p["Ra-ResponseWindowSize"],
                   grants=p["Number of UL grants per RAR"],
                   pdcch=p["Number of CCEs allocated for PDCCH"] // p["Number of CCEs per PDCCH"],
                   msg3_wait=s["5"] + 1, msg4_wait=s["7"] + 1, contention_timer=p["mac-ContentionResolutionTimer"],
                   backoff=p["Backoff Indicator"] * 1e-3,
                   harq_error=p["HARQ retransmission probability for Msg3 and Msg4 (non-adaptive HARQ)"] / 100,
                   harq_max=p["Maximum number of HARQ TX for Msg3 and Msg4 (non-adaptive HARQ)"])
        return cls(**{**par, **kw})

    @classmethod
    def nr(cls, config: RaConfig | None = None, pattern: str = "DDDSU", special=(11, 1, 2), scs_khz: float = 30,
           network_s: float = 0.003, **kw) -> "RachLoad":
        """A 5G cell: ``config`` (:class:`RaConfig`), TDD ``pattern`` as in
        :class:`propagon.stack.ProtocolBench`, processing times of TS 38.214
        and TS 38.213, ``network_s``: time the network takes from Msg3 to
        Msg4."""
        c = config or RaConfig()
        slot = 1e-3 / (scs_khz / 15)
        sym = slot / 14
        dl, ul = tdd_masks(pattern, special)
        fdd = pattern.upper() == "FDD"
        occ = PrachOccasions(c.prach, None if fdd else ul, sym)
        n = round(occ.period / slot)
        prach = np.zeros(n, int)
        last = np.zeros(n, int)
        for o in occ.list:
            k = int(o.start / slot + 1e-6)
            prach[k] += 1
            last[k] = max(last[k], math.ceil(o.end / slot - 1e-6) - k)
        n1, n2 = processing_symbols(scs_khz)
        par = dict(slot_s=slot, dl=dl.reshape(-1, 14).any(1), ul=ul.reshape(-1, 14).all(1), prach=prach,
                   preambles=c.preambles, max_transmissions=c.max_transmissions, window=c.window,
                   response_wait=int(last.max()) + math.ceil(n2 / 14), grants=4, pdcch=None,
                   msg3_wait=[k for _, k in msg3_offsets(scs_khz)], msg4_wait=1 + math.ceil(network_s / slot),
                   contention_timer=round(c.contention_timer / slot),
                   harq_rtt=math.ceil((n1 + n2) / 14) + 2, collision="msg3")
        return cls(**{**par, **kw})

    # -- run ----------------------------------------------------------------
    def _after(self, slot: int, mask) -> int:
        while not mask[slot % len(mask)]:
            slot += 1
        return slot

    def _msg3_slot(self, s: int) -> int | None:
        """Slot of Msg3 for a response in slot ``s``: the first uplink slot a
        grant can point to, or None."""
        if isinstance(self.msg3_wait, (int, np.integer)):
            return self._after(s + self.msg3_wait, self.ul)
        return next((s + k for k in self.msg3_wait if self.ul[(s + k) % len(self.ul)]), None)

    def run(self, start, seed=0) -> RachLoadResult:
        """Simulate devices whose first attempt is due at the times ``start``
        (s) until all are through or have given up."""
        rng = np.random.default_rng(seed)
        start = np.asarray(start, float)
        N, P, slot = len(start), len(self.prach), self.slot_s
        barred = np.zeros(N)
        if self.barring:
            factor, wait = self.barring
            k = np.arange(N)
            while k.size:
                k = k[rng.random(k.size) >= factor]
                barred[k] += (0.7 + 0.6 * rng.random(k.size)) * wait
        find = self.detection if callable(self.detection) else (lambda i: np.full(np.shape(i), float(self.detection)))
        count = np.zeros(N, int)
        begin, delay = np.full(N, np.nan), np.full(N, np.nan)
        slots = np.flatnonzero(self.prach)

        def occasion(t):
            """First PRACH slot that starts at time ``t`` or later."""
            n = np.ceil(np.asarray(t) / slot - 1e-9).astype(int)
            i = np.searchsorted(slots, n % P)
            return n // P * P + np.where(i < slots.size, slots[np.minimum(i, slots.size - 1)], P + slots[0])

        todo: dict[int, list] = {}                                    # PRACH slot -> device arrays
        table = slots.tolist()

        def plan(dev, t):
            if len(dev) < 8:                                          # the same without arrays, which is faster
                for d, x in zip(dev.tolist(), t.tolist()):
                    m = math.ceil(x / slot - 1e-9)
                    i = bisect_left(table, m % P)
                    s = m // P * P + (table[i] if i < len(table) else P + table[0])
                    todo.setdefault(s, []).append([d])
                return
            n = occasion(t)
            for s in np.unique(n):
                todo.setdefault(int(s), []).append(dev[n == s])

        def retry(dev, t):
            dev = np.asarray(dev, int)
            dev = dev[count[dev] < self.max_transmissions]
            if dev.size:
                plan(dev, t + rng.uniform(0.0, self.backoff, dev.size))

        def harq(n):
            """HARQ transmissions needed (0: all failed)."""
            k = rng.geometric(1.0 - self.harq_error, n)
            return np.where(k <= self.harq_max, k, 0)

        plan(np.arange(N), start + barred)
        answers: list = []                                            # [first slot, last slot, devices, lost pairs]
        msg4: list = []                                               # (ready slot, device, give-up slot)
        log = []
        s, busy_until = min(todo), 0
        end = 0
        while todo or answers or msg4 or s <= busy_until:
            if not answers and not msg4 and s > busy_until:
                s = max(s, min(todo))
            if s in todo:
                dev = np.concatenate(todo.pop(s))
                count[dev] += 1
                begin[dev] = np.where(np.isnan(begin[dev]), s * slot, begin[dev])
                occ = int(self.prach[s % P])
                pick = rng.integers(self.preambles * occ, size=dev.size)
                n = np.bincount(pick, minlength=self.preambles * occ)
                alone = n[pick] == 1
                seen = rng.random(dev.size) < find(count[dev])
                served, lost = [], []
                for o in range(occ):                                  # each occasion has its own response
                    k = pick // self.preambles == o
                    good = dev[k & alone & seen]
                    pairs = []
                    if self.collision == "msg3":
                        hit = k & ~alone & seen
                        pairs = [dev[hit & (pick == q)] for q in np.unique(pick[hit])]
                    got = [np.array([d]) for d in good] + pairs
                    order = rng.permutation(len(got))
                    answers.append([s + self.response_wait, s + self.response_wait + self.window,
                                    [got[i] for i in order]])
                    served += got
                quiet = dev[~seen | (~alone if self.collision != "msg3" else False)]
                lost.append(quiet)
                busy_until = max(busy_until, s + self.response_wait + self.window)
                retry(np.concatenate(lost), (s + self.response_wait + self.window) * slot)
                log.append((s * slot, dev.size, int((n > 0).sum()), int((n > 1).sum()), len(served)))
                end = max(end, s + self.response_wait + self.window)
            if self.dl[s % len(self.dl)]:
                free = self.pdcch if self.pdcch is not None else 1 << 30
                m3 = self._msg3_slot(s)
                for a in answers:
                    if a[0] <= s < a[1] and a[2] and free and m3 is not None:
                        free -= 1
                        now, a[2] = a[2][:self.grants], a[2][self.grants:]
                        for devs in now:
                            k3 = int(harq(1)[0]) if len(devs) == 1 else 0
                            last = m3 + ((k3 or self.harq_max) - 1) * self.harq_rtt
                            give_up = last + self.contention_timer
                            if k3:
                                msg4.append((last + self.msg4_wait, int(devs[0]), give_up))
                            else:                                     # nothing decoded: the timer runs out
                                retry(devs, give_up * slot)
                                busy_until = max(busy_until, s)
                                end = max(end, give_up)
                later = []
                for x in msg4:
                    ready, d, give_up = x
                    if s >= give_up:
                        retry([d], give_up * slot)
                    elif ready <= s and free:
                        free -= 1
                        k4 = int(harq(1)[0])
                        done = s + 1 + (k4 - 1) * self.harq_rtt
                        if k4 and done <= give_up:
                            delay[d] = done * slot - begin[d]
                            end = max(end, done)
                        else:
                            retry([d], give_up * slot)
                    else:
                        later.append(x)
                msg4 = later
            keep = []
            for a in answers:
                if s + 1 >= a[1]:
                    if a[2]:                                          # no room in the window
                        retry(np.concatenate(a[2]), a[1] * slot)
                else:
                    keep.append(a)
            answers = keep
            s += 1
        lg = np.array(log, float).reshape(-1, 5)
        first = min(int(round(np.nanmin(begin) / slot)), end)
        per = np.r_[0, np.cumsum(self.prach)]
        offered = lambda n: n // P * per[-1] + per[n % P]  # noqa: E731
        return RachLoadResult(begin, delay, count, lg[:, 0], lg[:, 1].astype(int), lg[:, 2].astype(int),
                              lg[:, 3].astype(int), lg[:, 4].astype(int),
                              int(self.preambles * (offered(end) - offered(first))), barred)


def compare_tr37868(devices=(5000, 10000, 30000), seed: int = 1) -> list[dict]:
    """The published LTE results of TR 37.868 (Tables 6.4.1.1.1 and
    6.4.1.2.1) next to the simulation: rows with ``duplex``, traffic
    ``model`` (1: uniform over 60 s, 2: Beta over 10 s), ``devices``,
    ``measure``, ``tr`` and ``propagon``."""
    names = {"Collision Probability": lambda r: 100 * r["collision_probability"],
             "Access Success Probability": lambda r: 100 * r["success"]}
    for a, b in (("Number of preamble transmissions", "preambles"), ("Access Delay (ms)", "delay_ms")):
        for c, d in (("Average", "mean"), ("10th percentile", "p10"), ("90th percentile", "p90")):
            names[f"{a}: {c}"] = lambda r, b=b, d=d: r[b][d]
    out = []
    for duplex, study in l3_tables()["rach_study"].items():
        cell = RachLoad.study_37868(duplex)
        for model in (1, 2):
            for i, n in enumerate(study["devices"]):
                if n not in devices:
                    continue
                rng = np.random.default_rng([seed, model, n])
                t = np.sort(rng.uniform(0, 60, n)) if model == 1 else beta_arrivals(n, 10.0, rng)
                r = cell.run(t, seed).summary()
                out += [dict(duplex=duplex, model=model, devices=n, measure=name, tr=v[i], propagon=names[name](r))
                        for m, name, v in study["results"] if m == model]
    return out
