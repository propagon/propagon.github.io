"""Propagon channels as channel models of Sionna PHY (3.3).

Sionna's link-level blocks take channel impulse responses ``(a, tau)`` from any
Python generator through ``sionna.phy.channel.CIRDataset``. :class:`CIRSource`
is such a generator for Propagon channels of every kind: 3GPP and measurement-based
channels of :class:`~propagon.Simulation`, ray-traced paths, stored scenarios and
imported ones::

    src = CIRSource.from_scenario(sc, tx_array=bs, rx_array=ue)     # or CIRSource(list_of_channels)
    model = src.dataset(batch_size=64)                              # a sionna CIRDataset
    channel = OFDMChannel(model, resource_grid)                     # Sionna's own block

``a`` has the shape ``[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths,
num_time_steps]`` and includes antennas, path loss and carrier phase; ``tau`` is
``[num_rx, num_tx, num_paths]`` in seconds. Only :meth:`CIRSource.dataset`
imports Sionna.
"""
from __future__ import annotations

import numpy as np

from .base import warn


def _links(sample):
    """One sample as rows (receivers) of channels (transmitters)."""
    if hasattr(sample, "coeff"):
        return [[sample]]
    rows = [[r] if hasattr(r, "coeff") else list(r) for r in sample]
    if not rows or any(len(r) != len(rows[0]) or not r for r in rows):
        raise ValueError("a sample must be a Channel, or a list (receivers) of lists (transmitters) of Channels")
    return rows


def cir_arrays(sample, num_paths: int | None = None, num_time_steps: int | None = None, excess_delay: bool = True,
               dtype=np.complex64):
    """Arrays ``(a, tau)`` of one :class:`~propagon.Channel`, or of a list over
    receivers of lists over transmitters.

    ``num_paths`` pads links with zero paths, or keeps the strongest ones.
    ``num_time_steps`` takes that many snapshots from the start. With
    ``excess_delay`` the earliest arrival at each receiver becomes delay zero
    (the receiver's timing; delay differences between transmitters are kept).
    Delays are those of the first snapshot; their change over time is in the
    phases of ``a``."""
    rows = _links(sample)
    R, S = len(rows), len(rows[0])
    U, V = rows[0][0].coeff.shape[1:3]
    T = min(c.coeff.shape[0] for r in rows for c in r)
    if num_time_steps is not None:
        if T < num_time_steps:
            raise ValueError(f"the channels have {T} snapshots, num_time_steps is {num_time_steps}")
        T = num_time_steps
    P = num_paths or max(max(c.coeff.shape[-1] for r in rows for c in r), 1)
    a = np.zeros((R, U, S, V, P, T), complex)
    tau = np.zeros((R, S, P))
    for i, row in enumerate(rows):
        first = min((float(c.delays[0].min()) for c in row if c.delays.shape[1]), default=0.0) if excess_delay else 0.0
        for j, c in enumerate(row):
            if c.coeff.shape[1:3] != (U, V):
                raise ValueError("all links of a sample need the same numbers of antennas")
            h, d = c.coeff[:T], c.delays[0]
            if h.shape[-1] > P:
                keep = np.sort(np.argsort(-np.sum(np.abs(h) ** 2, axis=(0, 1, 2)), kind="stable")[:P])
                h, d = h[..., keep], d[keep]
            n = h.shape[-1]
            a[i, :, j, :, :n] = np.moveaxis(h, 0, -1)
            tau[i, j, :n] = d - first
    return a.astype(dtype), tau.astype(np.zeros(0, dtype).real.dtype)


class CIRSource:
    """A source of impulse responses for Sionna's ``CIRDataset``.

    ``channels``: a list of samples, or a function without arguments that
    returns an iterator over them (called again for every pass, so it can draw new
    channels each time). A sample is a :class:`~propagon.Channel`, or a list over
    receivers of lists over transmitters.

    ``num_paths``: paths per link; default is the largest number in a list, and
    for functions that of the first ``probe`` samples (links with more keep
    their strongest). ``normalize=True`` scales every sample to an average gain of one per
    antenna pair and link, as Sionna's 3GPP models have. The other arguments are those of
    :func:`cir_arrays`.

    Calling the object returns the generator."""

    def __init__(self, channels, num_paths: int | None = None, num_time_steps: int | None = None,
                 excess_delay: bool = True, normalize: bool = False, dtype=np.complex64, probe: int = 32):
        self._make = channels if callable(channels) else (lambda s=list(channels): iter(s))
        self.num_time_steps, self.excess_delay = num_time_steps, bool(excess_delay)
        self.normalize, self.dtype = bool(normalize), dtype
        n, first = 0, None
        for k, sample in enumerate(self._make()):
            rows = _links(sample)
            first = first or rows
            n = max([n] + [c.coeff.shape[-1] for r in rows for c in r])
            if callable(channels) and k + 1 >= (1 if num_paths else probe):
                break
        if first is None:
            raise ValueError("no channels")
        self.num_paths = int(num_paths or max(n, 1))
        if self.num_time_steps is None:
            self.num_time_steps = int(first[0][0].coeff.shape[0])
        self.num_rx, self.num_tx = len(first), len(first[0])
        self.num_rx_ant, self.num_tx_ant = (int(v) for v in first[0][0].coeff.shape[1:3])

    @classmethod
    def from_scenario(cls, scenario, tx_array=None, rx_array=None, fc: float | None = None, tx_set: str | None = None,
                      rx_set: str | None = None, tx_index=0, num_rx: int = 1, num_time_steps: int = 1,
                      sampling_frequency: float = 1.0, tx_orientation=(0.0, 0.0, 0.0), rx_orientation=(0.0, 0.0, 0.0),
                      seed: int = 0, **kw):
        """Channels between the devices of an :class:`propagon.atlas.Scenario`,
        without tracing again.

        ``tx_index``: one transmitter or a list (their number becomes
        ``num_tx``). ``num_rx`` receivers are grouped at random into each sample
        (a new grouping every pass); receivers without a path to any of the
        transmitters are left out. ``num_time_steps`` snapshots at
        ``sampling_frequency`` (Hz) follow the Doppler shifts of the paths."""
        links = [l for l in scenario.links if (fc is None or abs(l["fc"] - fc) <= 1e-6 * fc)
                 and tx_set in (None, l["tx_set"]) and rx_set in (None, l["rx_set"])]
        if len(links) != 1:
            raise ValueError(f"{len(links)} stored links match: give tx_set, rx_set and fc")
        l = links[0]
        paths = [scenario.paths(l["tx_set"], l["rx_set"], l["fc"], int(t)) for t in np.atleast_1d(tx_index)]
        users = np.nonzero(np.any([p.valid.any(1) for p in paths], axis=0))[0]
        if len(users) < num_rx:
            raise ValueError(f"only {len(users)} receivers have paths")
        if len(users) < paths[0].n_rx:
            warn(f"{paths[0].n_rx - len(users)} of {paths[0].n_rx} receivers have no paths and are left out")
        times = np.arange(num_time_steps) / float(sampling_frequency) if num_time_steps > 1 else None
        chan = [p.to_channel(tx_array, rx_array, tx_orientation, rx_orientation, rx_index=users, times=times)
                for p in paths]
        rng = np.random.default_rng(seed)

        def draw():
            order = rng.permutation(len(users))
            for k in range(0, len(order) - num_rx + 1, num_rx):
                yield [[c[u] for c in chan] for u in order[k:k + num_rx]]
        kw.setdefault("num_paths", max(int(p.valid.sum(1).max()) for p in paths))
        out = cls(draw, num_time_steps=num_time_steps, **kw)
        out.receivers = users
        return out

    def __call__(self):
        for sample in self._make():
            a, tau = cir_arrays(sample, self.num_paths, self.num_time_steps, self.excess_delay, self.dtype)
            if self.normalize:
                g = np.mean(np.sum(np.abs(a) ** 2, axis=4), axis=(1, 3, 4), keepdims=True)[..., None]
                a = np.where(g > 0, a / np.sqrt(np.where(g > 0, g, 1.0)), 0).astype(self.dtype)
            yield a, tau

    def dataset(self, batch_size: int, **kw):
        """A ``sionna.phy.channel.CIRDataset`` over these channels: use it as the
        channel model of ``OFDMChannel``, ``TimeChannel`` or your own code.
        ``kw`` goes to its constructor (``precision``, ``device``)."""
        try:
            from sionna.phy.channel import CIRDataset
        except ImportError as e:
            raise ImportError("CIRSource.dataset needs Sionna: pip install sionna") from e
        return CIRDataset(self, batch_size, self.num_rx, self.num_rx_ant, self.num_tx, self.num_tx_ant, self.num_paths,
                          self.num_time_steps, **kw)

    def __repr__(self):
        return (f"CIRSource(num_rx={self.num_rx}, num_rx_ant={self.num_rx_ant}, num_tx={self.num_tx}, "
                f"num_tx_ant={self.num_tx_ant}, num_paths={self.num_paths}, num_time_steps={self.num_time_steps})")
