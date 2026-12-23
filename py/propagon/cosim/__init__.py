"""Propagon together with other simulators, step by step.

ns-3 and OMNeT++ simulate networks: applications, routers, queues, Wi-Fi.
Propagon simulates radio channels and the 5G radio network. Here they run at
the same time and share one clock. The other simulator can ask Propagon for

* the channel between any two of its nodes while they move: ray-traced in a
  scene or city, or from TR 38.901 and Propagon's other scenarios;
* a 5G network that carries its IP packets, with everything from
  :mod:`propagon.stack`: scheduling, retransmissions, handovers::

    from propagon.cosim import CoSimulation, RayTracedChannel
    from propagon.stack import ProtocolBench

    cosim = CoSimulation(channel=RayTracedChannel(scene, fc=3.5e9))
    result = cosim.run(["./ns3", "run", "my-simulation"], cwd="ns-3.49")

:func:`write_ns3_module` and :func:`write_omnetpp_project` write the part
that goes into the other simulator, :func:`write_cpp_client` the one for a
simulator of your own in C++. In Python :class:`Client` and
:class:`LiveNetwork` do the same, and :mod:`propagon.cosim.wire` describes the
messages for all others. On the command line it is ``propagon cosim``.
"""
from .cells import LiveCells, RayTracedCells
from .channel import FunctionChannel, LiveChannel, RayTracedChannel, StatisticalChannel, response
from .client import Client, LiveNetwork, PacketEvent
from .connectors import write_cpp_client, write_ns3_module, write_omnetpp_project
from .server import CoSimulation, CoSimulationResult
from .wire import ProtocolError

__all__ = ["Client", "CoSimulation", "CoSimulationResult", "FunctionChannel", "LiveCells", "LiveChannel",
           "LiveNetwork", "PacketEvent", "ProtocolError", "RayTracedCells", "RayTracedChannel", "StatisticalChannel",
           "response", "write_cpp_client", "write_ns3_module", "write_omnetpp_project"]
