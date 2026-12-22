"""The layer 2 stacks of every user over the network simulation of
Propagon System, downlink and uplink together.

:class:`StackSimulation` puts :class:`propagon.stack.StackDriver` on
:class:`propagon.system.DuplexSimulation`: its channels, interference, link
adaptation, MIMO, HARQ timing and frame structures (TDD, subband full duplex,
dynamic TDD) carry real MAC PDUs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..system.duplex_sim import DuplexSimulation, FrameConfig
from .driver import QosScheduler, StackDriver, StackResult
from .internet import Internet
from .latency import processing_symbols

__all__ = ["StackSimulation"]


@dataclass
class StackSimulation:
    """Protocol stacks over a simulated network.

    ``lb``: link budget of the network and its users; ``traffic``:
    :class:`propagon.system.Packets` in both directions; ``flows``: traffic
    flow name -> 5QI or :class:`BearerConfig`; ``frame``: a
    :class:`propagon.system.FrameConfig` (default DDDSU); ``scheduler``:
    ``"qos"`` (:class:`QosScheduler`), ``"pf"``, ``"rr"``, ``"max-rate"`` or a
    scheduler; ``capability``: UE processing capability for the processing
    delays; ``stack``: further arguments of :class:`StackDriver`; ``radio``:
    further arguments of :class:`propagon.system.DuplexSimulation`; ``apps``:
    applications on the phones (:mod:`propagon.stack.apps`), which can replace
    the traffic; ``internet``: the way to their servers."""
    lb: object
    traffic: object = None
    flows: dict | None = None
    n_slots: int = 2000
    frame: FrameConfig | None = None
    scheduler: object = "qos"
    capability: int = 1
    seed: int | None = 0
    stack: dict = field(default_factory=dict)
    radio: dict = field(default_factory=dict)
    apps: list = field(default_factory=list)
    internet: Internet | None = None

    def run(self) -> StackResult:
        fc = float(self.lb.network.cells[0].fc)
        scs = float(self.radio.get("scs") or (30e3 if fc < 10e9 else 120e3))
        n1, n2 = processing_symbols(scs / 1e3, self.capability)
        sym = 15.0 / scs / 14                                          # 1 ms at 15 kHz is one slot of 14 symbols
        kw = dict(tx_delay=n2 / 2 * sym, rx_delay=n1 / 2 * sym, apps=self.apps, internet=self.internet)
        drv = StackDriver(self.traffic, self.flows, len(self.lb.ues), **{**kw, **self.stack})
        sch = QosScheduler() if self.scheduler == "qos" else self.scheduler
        sim = DuplexSimulation(self.lb, frame=self.frame, scheduler=sch, n_slots=self.n_slots, seed=self.seed,
                               buffers=drv, **self.radio)
        r = sim.run()
        drv.finish(r.duration)
        return StackResult(drv, r.duration, {d: float(np.mean(r.ru[d]["type2"])) for d in ("DL", "UL")}, r)
