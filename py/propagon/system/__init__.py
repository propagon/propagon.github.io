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

System 2.0, module 2 (multi-user MIMO, massive MIMO and cell-free):
:class:`MUMIMOSimulation` (:mod:`propagon.system.mimo`) schedules up to 12
co-scheduled layers per cell from SRS channel estimates (TDD reciprocity
with the SRS period, power control and interference of the 3GPP
evaluations, LMMSE estimation), regularized zero-forcing precoding, greedy
user pairing on every RBG, per-layer link adaptation and HARQ;
:func:`evaluate_se` (:mod:`propagon.system.imt2020_se`) rebuilds the
IMT-2020 spectral efficiency evaluation of TR 37.910 Annex B.4.1
(:data:`SE_CASES`) against the companies' workbooks (:func:`reference_se`,
NR overhead by :func:`nr_overhead`). :mod:`propagon.system.cellfree` is
user-centric cell-free massive MIMO (:func:`cellfree_network`,
:class:`CellFreeEvaluation`): pilot assignment and AP clusters, MMSE
channel estimation, centralized (MMSE, P-MMSE, P-RZF, MR) and distributed
(L-MMSE, LP-MMSE, MR with optimal, nearly optimal or no large-scale fading
decoding) uplink, downlink precoding with fractional power allocation, the
closed forms for MR and the small-cell benchmark.

System 2.0, module 3 (duplex evolution and cross-link interference):
:mod:`propagon.system.duplex` builds the deployments of TR 38.858 (NR duplex
evolution: urban macro with clustered users, indoor office; clover-leaf
hexagonal cells with ``Network.hexagonal(rotation=30)``), the gNB-gNB and
UE-UE coupling links (:func:`gnb_gnb_links`, :func:`ue_ue_links`) and the
3GPP calibration of those links against the companies of R1-2304212
(:func:`calibrate_38858`, :func:`reference_38858`).
:class:`DuplexSimulation` (:mod:`propagon.system.duplex_sim`) runs downlink
and uplink in one slot loop with legacy TDD, subband full duplex
(:class:`FrameConfig`: the SBFD alternatives of TR 38.858 Annex A.7) or
dynamic TDD, every cross-link interference type of Annex A.2
(:class:`CLIConfig`: self-interference, co-site and inter-site gNB-gNB CLI,
UE-UE CLI with in-band emission, piecewise noise figure), SU-MIMO rank
adaptation in both directions and the UPT, latency and resource utilization
metrics of Annex A.4 (:class:`DuplexResult`); :func:`compare_sbfd` puts the
SBFD gains next to every company's result of the TR 38.858 Annex B
workbook (:func:`reference_sbfd`, :func:`sbfd_range`).

System 2.0, module 4 (ISAC and satellite networks):
:class:`SensingSimulation` (:mod:`propagon.system.sensing`) rebuilds the
Rel-20 NR sensing study TR 38.765 (UAV detection by gNB monostatic sensing:
UMa-AV with TR 36.777 aerial links, range-Doppler processing per TXRU port,
elevation alias resolution, clustering, multipath gate, fusion over one, 9 or
21 TRPs; :class:`SensingConfig`, :data:`BASELINE_1`, :data:`BASELINE_2`) and
compares the TR's metrics with the companies' results
(:func:`compare_38765`, :func:`reference_38765`).
:class:`SatelliteSimulation` (:mod:`propagon.system.satellite`) is the
single-satellite multi-beam downlink of TR 38.821 Sec. 6.1.1.3 (19 beams and
wrap tiers, TR 38.811 rural channel, FTP model 3 at a target resource
utilization, proportional fair, CSI and HARQ one round trip late, outer loop
scaled to the round trip; :class:`SatelliteConfig`), compared with Tables
6.1.1.3-1/-2 by :func:`compare_38821_sls`.

System 3.0, module 1 (energy and AI-RAN): :mod:`propagon.system.energy` is
the network energy model of TR 38.864 (:class:`PowerModel`: the BS power
states of Tables 5.1-1 to 5.1-5 with transition times and energies and the
scaling to bandwidth, antennas and transmit power; :class:`CommonSignals`
with SSB positions per TS 38.213, SIB1, CSI-RS and RACH;
:func:`energy` turns the slot activity of a :class:`DuplexSimulation` into
energy per power state with the cheapest feasible sleep in every idle
stretch) and rebuilds the TR's Set 1 system-level evaluation of SSB and SIB1
periodicity, number of SSBs, TxRU reduction and transmit power reduction
against every company result (:func:`evaluate_38864`,
:func:`compare_38864`, :func:`reference_38864`; cell DTX by
:func:`cell_dtx`). :mod:`propagon.system.ai_ran` is AI beam management as
in TR 38.843: spatial (:func:`bm_case1`) and temporal (:func:`bm_case2`)
Tx beam prediction with a NumPy MLP (:class:`BeamPredictor`) on the
TR 38.843 beam datasets of :func:`propagon.ai.beam_dataset`, compared with
the companies' workbooks by :func:`compare_38843`.

System 3.0, module 2 (scale): :mod:`propagon.system.scale` has the
:class:`BatchedAbstraction` (the MIESM link abstraction for whole arrays of
transmissions on the NumPy, PyTorch or CuPy backend, identical to the scalar
one), :func:`snapshot_throughput` (full-buffer rates of very many users) and
:class:`Campaign` (grids of simulation jobs run serially, on local processes
or as a SLURM job array, with a resumable result cache and seeds from
:func:`job_seed` that depend only on each job's parameters).

System 3.0, module 3 (digital twin): :mod:`propagon.system.twin` is a radio
digital twin of a real network: a LiDAR surface model of the real area
(:class:`SurfaceModel`), the real receivers with their measured noise floors,
a propagation model with distance, ITU-R P.526 diffraction over the surface
and clutter (:class:`RadioTwin`), calibrated on measurements
(:meth:`RadioTwin.fit`, links at the noise floor censored) and kept up to date
as measurements arrive (:meth:`RadioTwin.update`: per-receiver kriging of the
residuals; new receivers join from their first measurements); radio maps and
RSS localization. :func:`load_powder` and :func:`fetch_powder` read the POWDER
outdoor RSS dataset of the University of Utah (CC BY 4.0).

System 3.0, module 4 (6G evaluation and ns-3): :mod:`propagon.system.imt2030`
holds the IMT-2030 technical performance requirements as 3GPP TR 38.914
lists them (:func:`requirements`, read from the TR by
``tools/extract_38914.py``), its evaluation layouts (:func:`scenario_38914`),
6G evaluation cases with 7 GHz and 4 GHz carriers and 128-port arrays
(:data:`IMT2030_CASES`, :func:`evaluate_imt2030`), the TS 38.306 peak data
rate (:func:`peak_rate`) and a scorecard of spectral efficiency, user data
rate, area traffic capacity, peak rates, sensing and energy
(:func:`scorecard`). :mod:`propagon.system.ns3` exports a Propagon network
and its users to the ns-3 5G-LENA module (:func:`export_network`, with the
C++ program from :func:`write_program`), reads ns-3's per-user results back
(:func:`read_results`) and compares them with Propagon (:func:`compare`).

System 3.1 (GPU and ray-traced networks; roadmap Phase 1, matching Sionna
SYS): :mod:`propagon.system.rtnet` drives the System simulators with
Propagon's ray tracer instead of the stochastic channel: users in a scene
(:func:`rt_users`), a link budget from traced paths with every cell's antenna
on every path (:func:`rt_link_budget`), per-path MIMO channels with delays,
polarization and Doppler (:class:`RTNetworkChannel`, a drop-in for
:class:`NetworkChannel`), moving users re-traced along their tracks
(:func:`rt_trajectory`) and network SINR and rate maps (:func:`network_map`).
:mod:`propagon.system.batched` runs the downlink slot loop for many networks
at once on NumPy or PyTorch, CPU or GPU (:class:`BatchedSimulation`, the same
statistics as :class:`SystemSimulation`), with alpha-fair downlink power
control (:func:`fair_power_allocation`), differentiable expected goodput and
network utilities (:func:`expected_goodput`, :func:`network_utility`,
:func:`coverage_utility`) and base-station placement by gradient ascent
through the ray tracer (:func:`optimize_sites`).

System 3.2 (network planning and more RAN; roadmap Phase 3):
:mod:`propagon.system.stochastic` gives Poisson (stochastic-geometry)
networks on a torus and the closed-form coverage of the PPP downlink
(single tier, noise, shadowing, multi-tier) checked by Monte Carlo;
:mod:`propagon.system.planning` neighbour relations, PCI, frequency and
capacity planning on any link budget (stochastic or ray-traced);
:mod:`propagon.system.carriers` carrier aggregation with joint scheduling
and dual connectivity with a split bearer; :mod:`propagon.system.sidelink`
NR V2X Mode 2 sensing-based resource selection on the TR 37.885 highway;
:mod:`propagon.system.mec` edge-computing offloading over the network's
uplink.

6G radio study (draft): :mod:`propagon.system.study6g` has the base station
antennas of TR 38.760-1 V1.0.0 (:func:`bs_array_38760`). Its power model for
7 GHz and its traffic for immersive games are in :class:`PowerModel` and
:class:`XRTraffic`.
"""
from .budget import LinkBudget, link_budget, sinr_map, thermal_noise_dbm  # noqa: F401
from .network import Cell, DropRule, Network, UEs  # noqa: F401
from .calibration import calibrate_full, calibrate_layout, config1_bs_array, reference_cdf  # noqa: F401
from .fading import NetworkChannel, PortPattern  # noqa: F401
from . import study6g, traffic  # noqa: F401
from .study6g import bs_antennas_38760, bs_array_38760  # noqa: F401
from .traffic import (FTPModel1, FTPModel2, FTPModel3, FullBuffer, Packets, PeriodicTraffic, VoIPTraffic,  # noqa: F401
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

from . import mimo  # noqa: F401
from .mimo import MUMIMOSimulation, frame_timing  # noqa: F401
from . import imt2020_se  # noqa: F401
from .imt2020_se import SE_CASES, SEResult, evaluate_se, nr_overhead, reference_se  # noqa: F401
from . import cellfree  # noqa: F401
from .cellfree import (CellFreeEvaluation, CellFreeNetwork, assign_pilots_and_clusters,  # noqa: F401
                       cellfree_network, local_scattering_R)

from . import duplex  # noqa: F401
from .duplex import (CAL_CASES as DUPLEX_CASES, DuplexCalibration, GnbLinks, UeLinks, calibrate_38858,  # noqa: F401
                     cluster_drop, drop_38858, gnb_gnb_links, network_38858, reference_38858, reference_sbfd,
                     sbfd_range, ue_ue_links, uniform_drop)
from . import duplex_sim  # noqa: F401
from .duplex_sim import (SBFD_ALTS, SBFD_LOADS, CLIConfig, DuplexResult, DuplexSimulation, FrameConfig,  # noqa: F401
                         compare_sbfd, ftp3_traffic, ibe_db, sbfd_scenario, upt_metrics)

from . import sensing  # noqa: F401
from .sensing import (BASELINE_1, BASELINE_2, SensingConfig, SensingResult, SensingSimulation,  # noqa: F401
                      compare_38765, reference_38765)
from . import satellite  # noqa: F401
from .satellite import (SatelliteConfig, SatelliteResult, SatelliteSimulation, compare_38821_sls,  # noqa: F401
                        reference_38821_sls)

from . import energy  # noqa: F401
from .energy import (CommonSignals, EnergyReport, NESEvaluation, PowerModel, compare_38864,  # noqa: F401
                     evaluate_38864, reference_38864)
from . import ai_ran  # noqa: F401
from .ai_ran import BeamPredictor, BeamResult, bm_case1, bm_case2, compare_38843, reference_38843  # noqa: F401

from . import imt2030  # noqa: F401
from .imt2030 import IMT2030_CASES, evaluate_imt2030, peak_rate, scorecard  # noqa: F401
from . import ns3  # noqa: F401

from . import scale  # noqa: F401
from .scale import BatchedAbstraction, Campaign, job_seed, snapshot_throughput  # noqa: F401
from . import twin  # noqa: F401
from .twin import RadioTwin, RSSData, SurfaceModel, fetch_powder, load_powder  # noqa: F401

from . import rtnet  # noqa: F401
from .rtnet import (NetworkMap, RTNetworkChannel, RTTrajectory, network_map, rt_link_budget,  # noqa: F401
                    rt_trajectory, rt_users, sample_frequencies)
from . import batched  # noqa: F401
from .batched import (BatchedResult, BatchedSimulation, SiteOptimization, coverage_utility,  # noqa: F401
                      expected_goodput, fair_power_allocation, network_utility, optimize_sites)

from . import stochastic, planning, carriers, sidelink, mec  # noqa: F401,E402
from .stochastic import poisson_network, poisson_users, ppp_coverage, ppp_coverage_mc  # noqa: F401,E402
from .planning import capacity_plan, neighbour_relations, plan_frequencies, plan_pci  # noqa: F401,E402
from .carriers import carrier_aggregation, dual_connectivity, split_bearer  # noqa: F401,E402
from .sidelink import SidelinkConfig, simulate_sidelink  # noqa: F401,E402
from .mec import Tasks, plan_offloading, simulate_offloading  # noqa: F401,E402

__version__ = "3.2.1"
