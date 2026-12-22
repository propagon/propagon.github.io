"""Network slices: which slice a bearer belongs to, and how the slices share
the resource blocks of a cell.

A slice has the resource limits of the management model in TS 28.541 Clause
4.3.36 (RRMPolicyRatio, Release 19): a dedicated part that nobody else ever
gets, a minimum that is guaranteed when the slice needs it, and a maximum.
:class:`SliceShares` applies them on top of any scheduler, which still picks
the users inside a slice and shares what is left.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["RrmPolicyRatio", "Slice", "SliceShares"]


@dataclass(frozen=True, order=True)
class Slice:
    """A network slice by its identifier, the S-NSSAI (TS 23.003 Clause
    28.4.2). ``sst``: slice/service type, 0 to 255 (1: mobile broadband, 2:
    low latency, 3: Internet of Things); ``sd``: slice differentiator, 0 to
    0xFFFFFE, or -1 for none."""
    sst: int = 1
    sd: int = -1

    def __post_init__(self):
        if not (0 <= self.sst <= 255 and -1 <= self.sd < 0xFFFFFF):
            raise ValueError("a slice has a type sst from 0 to 255 and a differentiator sd from 0 to 0xFFFFFE")

    def __str__(self) -> str:
        return f"{self.sst}" if self.sd < 0 else f"{self.sst}-{self.sd:06x}"


@dataclass(frozen=True)
class RrmPolicyRatio:
    """Share of a cell's resource blocks for one slice, in percent.

    ``minimum``: the slice gets this much when it needs it, and others may
    use what it leaves; ``dedicated``: the part of the minimum that stays
    empty when the slice does not need it; ``maximum``: the slice never gets
    more."""
    minimum: float = 0.0
    maximum: float = 100.0
    dedicated: float = 0.0

    def __post_init__(self):
        if not 0 <= self.dedicated <= self.minimum <= self.maximum <= 100:
            raise ValueError("a share needs 0 <= dedicated <= minimum <= maximum <= 100 percent")


class _Credit:
    """Resource block groups that may be used: ``rate`` more in every slot.
    A slot uses whole groups, the fraction goes to the next slots; not more
    than two groups are saved."""
    __slots__ = ("rate", "value", "turn")

    def __init__(self, rate: float, turn: int):
        self.rate, self.value, self.turn = rate, 0.0, turn - 1

    def groups(self, turn: int) -> int:
        """Whole groups for the slot number ``turn``."""
        if turn != self.turn:
            self.value = min(self.value + self.rate * (turn - self.turn), self.rate + 2.0)
            self.turn = turn
        return max(int(self.value + 1e-9), 0)


class SliceShares:
    """The resource shares of all slices in all cells. ``groups``: resource
    block groups of every cell; ``ratios``: slice ->
    :class:`RrmPolicyRatio` for every cell, or -> a dict with one for
    ``"DL"`` and one for ``"UL"``.

    Over time a slice uses its share to the group, also when the share of one
    slot is not a whole number of groups. Retransmissions count as well and
    can lift a slice above its maximum for a slot; the following slots make
    up for it."""

    def __init__(self, groups, ratios: dict | None = None):
        self.groups = [int(k) for k in np.atleast_1d(groups)]
        self.used: dict = {}                                          # (cell, direction, slice) -> groups so far
        self._ratios: dict = {}                                       # (cell, direction) -> {slice: ratio}
        self._credit: dict = {}                                       # (cell, direction, slice) -> three credits
        for s, r in (ratios or {}).items():
            for d in ("DL", "UL"):
                self.set(s, r[d] if isinstance(r, dict) else r, direction=d)

    def __bool__(self) -> bool:
        return bool(self._ratios)

    def get(self, s: Slice, cell: int = 0, direction: str = "DL") -> RrmPolicyRatio:
        """The share of a slice in a cell."""
        return self._ratios.get((cell, direction), {}).get(s, RrmPolicyRatio())

    def table(self, cell: int = 0, direction: str = "DL") -> dict:
        """All slices with a share of their own in a cell."""
        return dict(self._ratios.get((cell, direction), {}))

    def set(self, s: Slice, ratio: RrmPolicyRatio | None, cell: int | None = None, direction: str | None = None):
        """Set the share of a slice, None: no limits. ``cell`` and
        ``direction``: default all and both. The minimum shares of all slices
        have to fit in 100 %."""
        self.update({s: ratio}, cell, direction)

    def update(self, ratios: dict, cell: int | None = None, direction: str | None = None):
        """Set the shares of several slices at once (slice -> ratio), as
        :meth:`set` does for one."""
        where = [(c, d) for c in (range(len(self.groups)) if cell is None else (cell,))
                 for d in (("DL", "UL") if direction is None else (direction,))]
        tables = [{**self._ratios.get(w, {}), **ratios} for w in where]
        for rows in tables:
            if sum(r.minimum for r in rows.values() if r is not None) > 100 + 1e-9:
                raise ValueError("the minimum shares of the slices add up to more than 100 %")
        for w, rows in zip(where, tables):
            self._ratios[w] = {s: r for s, r in rows.items() if r is not None}
            if not self._ratios[w]:
                del self._ratios[w]
            for s, r in ratios.items():
                credit = self._credit.get((*w, s))
                if r is None:
                    self._credit.pop((*w, s), None)
                elif credit:                                          # what is saved stays
                    for c, x in zip(credit, (r.minimum, r.maximum, r.dedicated)):
                        c.rate = self.groups[w[0]] * x / 100

    # -- one slot of one cell ---------------------------------------------------
    def divide(self, cell: int, direction: str, turn: int, of: list, free: int, taken: dict, ask) -> np.ndarray:
        """Share the ``free`` groups of a slot between requests; returns the
        groups for each of them.

        ``turn``: number of the slot among those of ``direction``; ``of``:
        the slice of every request (None: signalling, which goes first and
        has no limit); ``taken``: slice -> groups that retransmissions use in
        this slot; ``ask(requests, groups, got)``: how the scheduler would
        share ``groups`` between some of the requests (their indices) when
        every request already has ``got``."""
        rows = self._ratios.get((cell, direction), {})
        K, used, got = self.groups[cell], dict(taken), np.zeros(len(of), int)
        credit, sure, most, own = {}, {}, {}, {}
        for s, r in rows.items():
            c = self._credit.get((cell, direction, s))
            if c is None:
                c = self._credit[cell, direction, s] = tuple(
                    _Credit(K * x / 100, turn) for x in (r.minimum, r.maximum, r.dedicated))
            credit[s] = c
            sure[s], most[s], own[s] = (x.groups(turn) for x in c)

        def give(idx: list, k) -> int:
            for i, n in zip(idx, k):
                got[i] += n
                used[of[i]] = used.get(of[i], 0) + int(n)
            return int(np.sum(k))

        def requests(slices) -> list:
            return [i for i, s in enumerate(of) if s in slices]

        rest = free
        first = requests([None])
        if first and rest > 0:
            rest -= give(first, ask(first, rest, got))
        data = [s for s in dict.fromkeys(of) if s is not None]
        for s in sorted((s for s in data if s in rows), key=lambda s: credit[s][0].rate - credit[s][0].value):
            k = min(sure[s] - used.get(s, 0), rest)                   # what it is guaranteed
            if k > 0:
                idx = requests([s])
                rest -= give(idx, ask(idx, k, got))
        rest -= sum(max(own[s] - used.get(s, 0), 0) for s in rows)    # these stay empty
        room = {s: most[s] - used.get(s, 0) if s in rows else K for s in data}
        left = [s for s in data if room[s] > 0]
        while rest > 0 and left:                                      # the others share the rest
            idx = requests(left)
            k = ask(idx, rest, got)
            wish = {s: sum(int(n) for i, n in zip(idx, k) if of[i] == s) for s in left}
            over = [s for s in left if wish[s] > room[s]]
            if not over:
                give(idx, k)
                break
            for s in over:                                            # up to its maximum, then again without it
                idx = requests([s])
                rest -= give(idx, ask(idx, min(room[s], rest), got)) if rest > 0 else 0
                left.remove(s)
        for s, n in used.items():
            self.used[cell, direction, s] = self.used.get((cell, direction, s), 0) + n
        for s in rows:
            n = used.get(s, 0)
            credit[s][0].value -= min(n, sure[s])
            credit[s][1].value -= n
            credit[s][2].value -= own[s]
        return got
