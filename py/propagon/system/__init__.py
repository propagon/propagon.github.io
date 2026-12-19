"""Propagon System: system-level simulation on Propagon channels.

Propagon System is a separate product line with its own version numbers
(System 1.0: multi-cell networks; 2.0: mobility and advanced RAN; 3.0: 6G
network digital twin). It ships inside the ``propagon`` package as the
``propagon.system`` subpackage; ``propagon.system.__version__`` is the System
version, independent of the channel model's version.

Module 1 (layouts): :class:`Network` (hexagonal multi-site layouts with
wrap-around, macro plus small cells, indoor floors, real-map sites, presets
from TR 38.901 and Report ITU-R M.2412), user drops (:class:`DropRule`,
:class:`UEs`) and the large-scale :func:`link_budget` (coupling loss, cell
association, SINR and geometry) with :func:`sinr_map`.

Module 2 (users and traffic): :class:`NetworkChannel` (TR 38.901 Sec. 7.5
fast-fading MIMO channels per resource block for every user and its
strongest sites, Doppler, port patterns) and the traffic models of
:mod:`propagon.system.traffic` (full buffer, FTP models 1-3, XR per TR
38.838, periodic streams); :func:`calibrate_full` checks coupling loss and
wideband SIR with fast fading against the 3GPP campaign.

Module 3 (scheduling): :class:`SystemSimulation`, a slot-level downlink and
uplink simulator (round-robin, proportional-fair and max-rate schedulers on
RBGs, delayed CSI, eigen-beamforming and MMSE-IRC, HARQ with chase
combining, outer-loop link adaptation, TS 38.213 uplink power control) and
the link abstraction of :mod:`propagon.system.abstraction`
(:class:`LinkAbstraction` interface with NR MCS/TBS tables from TS 38.214,
the default :class:`MIESMAbstraction` placeholder and
:class:`TableAbstraction` for link-level BLER tables, for example from
Propagon Link).

Module 4 (KPIs): :func:`kpis` and :class:`KPIReport` with the metrics of
TR 36.814 (user and user-perceived throughput, served and normalized cell
throughput, resource utilization, file dropping), Reports ITU-R M.2410-0 and
M.2412-0 (average and 5th percentile user spectral efficiency, user
experienced data rate, area traffic capacity, :data:`IMT2020` requirements)
and TR 38.838 (packet delay, XR UE satisfaction, :func:`xr_capacity`);
:func:`run_drops` for several user drops and :func:`run_loads` for nested
drops at several loads (capacity curves).

Module 5 (calibration): :func:`calibrate_imt2020` rebuilds the configurations
of the 3GPP IMT-2020 self-evaluation calibration (RP-180524, 12 to 20
companies per configuration, averages in TR 37.910 Annex A) with their antenna sub-arrays, beam sets and
port-0 RSRP attachment, and compares coupling gain and DL geometry with the
companies' mean and range (:func:`reference_imt2020`).

System 2.0, module 1 (mobility): :mod:`propagon.system.mobility` moves users
along trajectories (:class:`Hotspot`, :class:`WrapAround`, :class:`Path`)
with spatially consistent large-scale maps (:class:`HetNet36814`,
:class:`NetworkPropagation`) and fast fading (:class:`TapFading`), and
simulates the layer-3 filtered RSRP, event A3 / A5 with time-to-trigger,
handover preparation and execution, radio link monitoring with T310
(:class:`Handover`, :class:`RadioLinkMonitoring`) and, for NR, SSB beams,
serving-beam switching and beam failure recovery (:class:`Beams`).
:class:`MobilitySimulation` gives handover failures, ping-pongs, times of
stay and radio link failures (:class:`MobilityResult`);
:func:`calibrate_36839` rebuilds the 3GPP HetNet mobility calibration of
TR 36.839 against the company results (:func:`reference_36839`).
"""
from .budget import LinkBudget, link_budget, sinr_map, thermal_noise_dbm  # noqa: F401
from .network import Cell, DropRule, Network, UEs  # noqa: F401
from .calibration import calibrate_full, calibrate_layout, config1_bs_array, reference_cdf  # noqa: F401
from .fading import NetworkChannel, PortPattern  # noqa: F401
from . import traffic  # noqa: F401
from .traffic import (FTPModel1, FTPModel2, FTPModel3, FullBuffer, Packets, PeriodicTraffic,  # noqa: F401
                      XRTraffic, mixed_arrivals)
from . import abstraction  # noqa: F401
from .abstraction import (MCS, LinkAbstraction, MIESMAbstraction, TableAbstraction, mcs_table,  # noqa: F401
                          rbg_size, tbs)
from .scheduler import MaxRate, OuterLoop, ProportionalFair, RoundRobin, Scheduler  # noqa: F401
from .simulation import SimulationResult, SystemSimulation  # noqa: F401
from . import kpi  # noqa: F401
from .kpi import (IMT2020, KPIReport, harmonic_mean_cell_throughput, kpis, run_drops, run_loads,  # noqa: F401
                  xr_capacity)
from .budget import RMaLMLC, resolve_scenario  # noqa: F401
from . import imt2020  # noqa: F401
from .imt2020 import CASES as IMT2020_CASES  # noqa: F401
from .imt2020 import (IMT2020Calibration, bs_array_imt2020, calibrate_imt2020, network_imt2020,  # noqa: F401
                      reference_imt2020, ue_array_imt2020)

from . import mobility  # noqa: F401
from .mobility import (Beams, Calibration36839, Handover, HetNet36814, Hotspot, MobilityResult,  # noqa: F401
                       MobilitySimulation, NetworkPropagation, Path, RadioLinkMonitoring, TapFading,
                       WrapAround, calibrate_36839, network_36839, reference_36839)

__version__ = "1.1.0"
