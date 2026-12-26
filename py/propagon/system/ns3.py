"""Propagon System and ns-3: export a network to the ns-3 5G-LENA module,
run it there, and read the results back.

System 3.0, module 4 (System 3.0.0).

:func:`export_network` writes the cells (position, sector bearing, transmit
power), the users (position and serving cell) and the radio configuration
(carrier, bandwidth, numerology, TR 38.901 scenario, antennas, noise
figures) of a :class:`~propagon.system.LinkBudget` to a plain-text
``scenario.txt``. :data:`NS3_PROGRAM` (written by :func:`write_program`) is
an ns-3 program for the 5G-LENA NR module (checked with ns-3.49 and
5G-LENA v5.3) that builds the same network with the 3GPP TR 38.901 channel
of ns-3, attaches every user to its strongest cell in ns-3's channel (or to
the cell Propagon chose, ``attach="propagon"``), runs full-buffer downlink UDP traffic and writes every user's mean downlink data and
control SINR and throughput to ``results.txt``; :func:`read_results` reads it, and
:func:`compare` puts the ns-3 SINR next to Propagon's.

    from propagon.system import Network, link_budget, ns3
    lb = link_budget(net, net.drop_ues(10, rng=rng), association="coupling")
    ns3.export_network(lb, "run/")              # run/scenario.txt
    ns3.write_program("ns-3/scratch/")          # propagon-network.cc
    # in ns-3:  ./ns3 run "propagon-network --scenario=run/scenario.txt --output=run/results.txt"
    res = ns3.read_results("run/results.txt")
    cmp = ns3.compare(lb, res)

Only what both simulators share is exported: cells with one antenna panel
each (ns-3 ``UniformPlanarArray`` of 3GPP or isotropic elements, mechanical
downtilt and bearing), single-panel UEs, one carrier, full buffer. The
antenna, downtilt, carrier, bandwidth, scenario and noise figure are common
to all cells in the file, so a network where they differ is refused. ns-3
draws its own large-scale and fast fading (its own random streams), so the
comparison is statistical (distributions over users), not user by user.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

__all__ = ["export_network", "write_program", "read_results", "compare", "NS3_PROGRAM", "NS3_SCENARIOS",
           "Ns3Results"]

#: Propagon TR 38.901 scenario names -> ns-3 NrChannelHelper scenario names.
NS3_SCENARIOS = {"UMa": "UMa", "UMi": "UMi", "UMi-Street-Canyon": "UMi", "RMa": "RMa",
                 "InH-Office-Open": "InH-OfficeOpen", "InH-Office-Mixed": "InH-OfficeMixed",
                 "InF": "InF"}


def _element(cell) -> tuple:
    """(rows, cols, vertical / horizontal spacing in wavelengths, element) of a cell's antenna, as far as
    ns-3's UniformPlanarArray can hold it."""
    a = cell.antenna
    if a is None:
        return 1, 1, 0.5, 0.5, "iso"
    rows = int(getattr(a, "rows", 1) or 1)
    cols = int(getattr(a, "cols", 1) or 1)
    el = str(getattr(a, "element", "omni"))
    return (rows, cols, float(getattr(a, "v_spacing", 0.5)), float(getattr(a, "h_spacing", 0.5)),
            "3gpp" if el.startswith("3gpp") else "iso")


def export_network(lb, folder, sim_time_s: float = 0.4, warmup_s: float = 0.1, rate_mbps: float | None = None,
                   numerology: int = 1, shadowing: bool = True, seed: int = 1, cells=None,
                   scheduler: str = "ns3::NrMacSchedulerOfdmaPF", ue_noise_figure_db: float | None = None,
                   attach: str = "max_rsrp", pattern: str = "F|F|F|F|F|F|F|F|F|F|", app_start_s: float = 0.4,
                   dump_pathloss: bool = False, filename: str = "scenario.txt") -> Path:
    """Write the network and users of the link budget ``lb`` as
    ``folder/scenario.txt`` for :data:`NS3_PROGRAM`, and the exported users'
    and cells' indices in ``lb`` as ``folder/propagon_users.npy`` and
    ``folder/propagon_cells.npy``. ``rate_mbps``:
    offered downlink rate per user (default: 10 bit/s/Hz of the cell
    bandwidth shared by the users of the busiest cell, enough to keep every
    cell busy); ``cells``: indices of the cells to keep (default all; their
    users are those ``lb.serving`` attaches to them); ``attach``:
    ``"max_rsrp"`` (5G-LENA's initial access attaches every user to its
    strongest cell in ns-3's own channel), ``"strongest"`` (the strongest
    cell by ns-3's path loss, shadow fading and gNB element gain, without
    fast fading) or ``"propagon"`` (the cell of ``lb.serving``);
    ``dump_pathloss``: ns-3 also writes the received power of every cell at
    every user without antennas (``pathloss.txt`` and, at the start of the
    run, ``pathloss.txt.0``; dBm for 0 dBm transmitted, users by cells);
    ``pattern``: the 5G-LENA TDD pattern (default flexible slots, which
    carry the uplink control that random access needs); traffic starts at
    ``app_start_s`` (after the users have connected), statistics
    ``warmup_s`` later; traffic runs for ``sim_time_s``. Returns the file path."""
    if attach not in ("max_rsrp", "strongest", "propagon"):
        raise ValueError("attach: 'max_rsrp', 'strongest' or 'propagon'")
    net, ues = lb.network, lb.ues
    keep = np.arange(net.n_cells) if cells is None else np.asarray(sorted(set(int(c) for c in cells)))
    pos = {int(c): i for i, c in enumerate(keep)}
    c0 = net.cells[int(keep[0])]
    scen = NS3_SCENARIOS.get(c0.scenario)
    if scen is None:
        raise ValueError(f"no ns-3 channel scenario for {c0.scenario!r}; known: {sorted(NS3_SCENARIOS)}")
    rows, cols, dv, dh, el = _element(c0)
    for name, get in (("carrier", lambda c: float(c.fc)), ("bandwidth", lambda c: float(c.bandwidth)),
                      ("scenario", lambda c: c.scenario), ("antenna", _element),
                      ("electrical tilt", lambda c: getattr(c.antenna, "electrical_tilt", None)),
                      ("downtilt", lambda c: float(c.downtilt)),
                      ("noise figure", lambda c: float(c.noise_figure_db))):
        if len({get(net.cells[int(c)]) for c in keep}) > 1:
            raise ValueError(f"the exported cells differ in {name}, which the ns-3 program sets once for all cells; "
                             "export the cells that share it with cells=...")
    if getattr(c0.antenna, "electrical_tilt", None) is not None:
        warnings.warn("the cells' fixed electrical tilt is not exported: ns-3 steers the array to every user", stacklevel=2)
    if net.wrap is not None:
        warnings.warn("ns-3 has no wrap-around: users at the border see less interference there than in Propagon",
                      stacklevel=2)
    serving = np.asarray(lb.serving, int)
    sel = np.isin(serving, keep)
    if rate_mbps is None:                        # 10 bit/s/Hz offered to the busiest cell: every cell stays busy
        per = np.bincount(serving[sel], minlength=net.n_cells).max()
        rate_mbps = 10.0 * c0.bandwidth / 1e6 / max(per, 1)
    nf = ue_noise_figure_db if ue_noise_figure_db is not None else float(getattr(net, "ue_noise_figure_db", 9.0))
    lines = ["# Propagon System network for ns-3 5G-LENA (propagon.system.ns3)",
             f"# {getattr(net, 'name', '')}",
             f"fc_hz {c0.fc:.6g}", f"bandwidth_hz {c0.bandwidth:.6g}", f"numerology {int(numerology)}",
             f"scenario {scen}", f"shadowing {int(bool(shadowing))}", f"seed {int(seed)}",
             f"gnb_rows {rows}", f"gnb_cols {cols}", f"gnb_vspacing {dv:.4g}", f"gnb_hspacing {dh:.4g}",
             f"gnb_downtilt_deg {float(c0.downtilt):.4g}", f"gnb_element {el}",
             "ue_rows 1", "ue_cols 1", f"gnb_nf {float(c0.noise_figure_db):.4g}", f"ue_nf {nf:.4g}",
             f"sim_time_s {float(sim_time_s):.6g}", f"warmup_s {float(warmup_s):.6g}",
             f"rate_mbps {float(rate_mbps):.6g}", f"scheduler {scheduler}", f"attach {attach}",
             f"pattern {pattern}", f"app_start_s {float(app_start_s):.6g}"]
    for c in keep:
        cell = net.cells[int(c)]
        x, y, z = cell.position
        lines.append(f"gnb {x:.3f} {y:.3f} {z:.3f} {float(cell.azimuth):.4f} {float(cell.power_dbm):.4f}")
    P = np.asarray(ues.position, float)
    for u in np.flatnonzero(sel):
        x, y, z = P[u]
        lines.append(f"ue {x:.3f} {y:.3f} {z:.3f} {pos[int(serving[u])]}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if dump_pathloss:
        lines.insert(lines.index(f"attach {attach}") + 1, f"pathloss_file {(folder / 'pathloss.txt').resolve()}")
    f = folder / filename
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.save(folder / "propagon_users.npy", np.flatnonzero(sel))
    np.save(folder / "propagon_cells.npy", keep)
    return f


def write_program(folder, name: str = "propagon-network.cc") -> Path:
    """Write :data:`NS3_PROGRAM` to ``folder`` (ns-3's ``scratch/``)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / name
    f.write_text(NS3_PROGRAM, encoding="utf-8")
    return f


@dataclass
class Ns3Results:
    """Per-user results of an ns-3 run: ``ue`` (index in the export), ``cell``
    (ns-3 cell id), ``serving`` (exported cell index), ``sinr_db`` (mean
    downlink data SINR over the run after the warm-up, NaN if never
    scheduled), ``samples``, ``rx_packets``, ``throughput_mbps``,
    ``ctrl_sinr_db`` (mean SINR of the downlink control symbols, measured
    in every slot while every cell sends its control channel: the
    full-load wideband SINR), ``ctrl_samples``; ``users`` and ``cells``: the
    exported users and cells in the link budget (None if the files that
    :func:`export_network` wrote are not next to the results)."""
    ue: np.ndarray
    cell: np.ndarray
    serving: np.ndarray
    sinr_db: np.ndarray
    samples: np.ndarray
    rx_packets: np.ndarray
    throughput_mbps: np.ndarray
    ctrl_sinr_db: np.ndarray
    ctrl_samples: np.ndarray
    users: np.ndarray | None = None
    cells: np.ndarray | None = None


def read_results(path) -> Ns3Results:
    """Read ``results.txt`` written by :data:`NS3_PROGRAM`, and the lists of
    exported users and cells if they are in the same folder."""
    ids = [np.load(f) if f.is_file() else None
           for f in (Path(path).parent / f"propagon_{k}.npy" for k in ("users", "cells"))]
    a = np.loadtxt(path, comments="#", ndmin=2)
    s, c = a[:, 4].copy(), a[:, 8].copy()
    s[s <= -998] = np.nan
    c[c <= -998] = np.nan
    return Ns3Results(a[:, 0].astype(int), a[:, 1].astype(int), a[:, 3].astype(int), s, a[:, 5].astype(int),
                      a[:, 6].astype(int), a[:, 7], c, a[:, 9].astype(int), *ids)


def compare(lb, res, users=None, realizations: int = 20, shadowing: bool = True, seed: int = 0,
            percentiles=(5, 10, 25, 50, 75, 90, 95), cells=None) -> dict:
    """Propagon's full-load downlink SINR of the exported users next to
    ns-3's (``res``: one :class:`Ns3Results` or a list of runs, pooled).
    Propagon's side pools ``realizations`` link budgets of the same users
    (LOS states and, with ``shadowing``, shadow fading drawn anew, users
    attached to their strongest cell), since ns-3 draws its own. ``users``
    and ``cells``: the exported users' and cells' indices in ``lb`` (default:
    those :func:`read_results` found next to the results, else all). Only the
    exported cells interfere, as in ns-3. Returns percentiles of both, their difference
    and the ns-3 throughput."""
    from .budget import link_budget
    runs = res if isinstance(res, (list, tuple)) else [res]
    if users is None:
        users = runs[0].users if runs[0].users is not None else np.arange(lb.n_ues)
    if cells is None:
        cells = runs[0].cells if runs[0].cells is not None else np.arange(lb.network.n_cells)
    users = np.asarray(users, int)
    net = replace(lb.network, cells=[lb.network.cells[int(c)] for c in sorted(set(np.asarray(cells, int).tolist()))])
    ues = lb.ues.subset(users)
    p = []
    for k in range(int(realizations)):
        b = link_budget(net, ues, seed=int(seed) + k, association="rsrp", shadowing=shadowing)
        p.append(np.asarray(b.sinr_db(1.0), float))
    p = np.concatenate(p)
    c = np.concatenate([r.ctrl_sinr_db for r in runs])
    d = np.concatenate([r.sinr_db for r in runs])
    th = np.concatenate([r.throughput_mbps for r in runs])
    c, d = c[np.isfinite(c)], d[np.isfinite(d)]
    q = np.asarray(percentiles, float)
    a, b = np.percentile(p, q), np.percentile(c, q)
    return dict(percentiles=q.tolist(), propagon_db=np.round(a, 2).tolist(), ns3_db=np.round(b, 2).tolist(),
                diff_db=np.round(a - b, 2).tolist(), ns3_data_db=np.round(np.percentile(d, q), 2).tolist(),
                n_propagon=int(len(p)), n_ns3=int(len(c)), realizations=int(realizations),
                ns3_throughput_mbps=dict(p5=round(float(np.percentile(th, 5)), 3),
                                         p50=round(float(np.median(th)), 3), mean=round(float(np.mean(th)), 3)),
                cdf=dict(propagon=np.round(np.percentile(p, np.arange(0, 101, 2)), 2).tolist(),
                         ns3=np.round(np.percentile(c, np.arange(0, 101, 2)), 2).tolist()))


#: The ns-3 program (C++, ns-3.49 with 5G-LENA v5.3) that runs an exported network.
NS3_PROGRAM = r'''
// Propagon System -> ns-3 5G-LENA: runs a network exported by
// propagon.system.ns3.export_network (scenario.txt) with full-buffer
// downlink traffic and writes the per-UE DL data SINR and throughput
// (results.txt) for propagon.system.ns3.read_results.
//
// Build: copy into ns-3's scratch/ folder (ns-3.49, 5G-LENA v5.3), then
//   ./ns3 run "propagon-network --scenario=/path/scenario.txt --output=/path/results.txt"
#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"

#include <fstream>
#include <map>
#include <sstream>

using namespace ns3;

namespace
{
struct Site
{
    double x, y, z, bearing, power;
};

struct Ue
{
    double x, y, z;
    int serving;
};

std::map<uint64_t, std::pair<double, uint64_t>> g_sinr; // (cell << 16 | rnti) -> (sum linear, count)
std::map<uint64_t, std::pair<double, uint64_t>> g_ctrl; // the same for the DL control SINR (every slot)

void
DlSinr(uint16_t cellId, uint16_t rnti, double sinr, uint16_t bwp)
{
    auto& e = g_sinr[(uint64_t(cellId) << 16) | rnti];
    e.first += sinr;
    e.second += 1;
}

void
DlCtrlSinr(uint16_t cellId, uint16_t rnti, double sinr, uint16_t bwp)
{
    auto& e = g_ctrl[(uint64_t(cellId) << 16) | rnti];
    e.first += sinr;
    e.second += 1;
}
} // namespace

int
main(int argc, char* argv[])
{
    std::string scenarioFile = "scenario.txt";
    std::string outputFile = "results.txt";
    CommandLine cmd(__FILE__);
    cmd.AddValue("scenario", "Scenario file written by Propagon", scenarioFile);
    cmd.AddValue("output", "Results file read by Propagon", outputFile);
    cmd.Parse(argc, argv);

    std::map<std::string, std::string> p;
    std::vector<Site> sites;
    std::vector<Ue> ues;
    std::ifstream in(scenarioFile);
    NS_ABORT_MSG_IF(!in.good(), "cannot read " << scenarioFile);
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty() || line[0] == '#')
        {
            continue;
        }
        std::istringstream s(line);
        std::string key;
        s >> key;
        if (key == "gnb")
        {
            Site g;
            s >> g.x >> g.y >> g.z >> g.bearing >> g.power;
            sites.push_back(g);
        }
        else if (key == "ue")
        {
            Ue u;
            s >> u.x >> u.y >> u.z >> u.serving;
            ues.push_back(u);
        }
        else
        {
            std::string v;
            s >> v;
            p[key] = v;
        }
    }
    auto num = [&](const std::string& k) { return std::stod(p.at(k)); };
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(uint64_t(num("seed")));

    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(999999999));
    Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod", TimeValue(MilliSeconds(0)));

    NodeContainer gnbNodes;
    gnbNodes.Create(sites.size());
    NodeContainer ueNodes;
    ueNodes.Create(ues.size());
    MobilityHelper mob;
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    Ptr<ListPositionAllocator> gp = CreateObject<ListPositionAllocator>();
    for (auto& g : sites)
    {
        gp->Add(Vector(g.x, g.y, g.z));
    }
    mob.SetPositionAllocator(gp);
    mob.Install(gnbNodes);
    Ptr<ListPositionAllocator> up = CreateObject<ListPositionAllocator>();
    for (auto& u : ues)
    {
        up->Add(Vector(u.x, u.y, u.z));
    }
    mob.SetPositionAllocator(up);
    mob.Install(ueNodes);

    Ptr<NrPointToPointEpcHelper> epc = CreateObject<NrPointToPointEpcHelper>();
    Ptr<IdealBeamformingHelper> bf = CreateObject<IdealBeamformingHelper>();
    Ptr<NrHelper> nr = CreateObject<NrHelper>();
    nr->SetBeamformingHelper(bf);
    nr->SetEpcHelper(epc);
    bf->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));
    epc->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(0)));

    CcBwpCreator cc;
    CcBwpCreator::SimpleOperationBandConf conf(num("fc_hz"), num("bandwidth_hz"), 1);
    OperationBandInfo band = cc.CreateOperationBandContiguousCc(conf);
    Ptr<NrChannelHelper> ch = CreateObject<NrChannelHelper>();
    ch->ConfigureFactories(p.at("scenario"), "Default", "ThreeGpp");
    ch->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(0)));
    ch->SetPathlossAttribute("ShadowingEnabled", BooleanValue(num("shadowing") != 0));
    ch->AssignChannelsToBands({band});
    BandwidthPartInfoPtrVector bwps = CcBwpCreator::GetAllBwps({band});

    nr->SetSchedulerTypeId(TypeId::LookupByName(p.count("scheduler") ? p.at("scheduler")
                                                                     : "ns3::NrMacSchedulerOfdmaPF"));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(uint32_t(num("gnb_rows"))));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(uint32_t(num("gnb_cols"))));
    nr->SetGnbAntennaAttribute("AntennaHorizontalSpacing", DoubleValue(num("gnb_hspacing")));
    nr->SetGnbAntennaAttribute("AntennaVerticalSpacing", DoubleValue(num("gnb_vspacing")));
    nr->SetGnbAntennaAttribute("DowntiltAngle", DoubleValue(num("gnb_downtilt_deg") * M_PI / 180.0));
    if (p.at("gnb_element") == "3gpp")
    {
        nr->SetGnbAntennaAttribute("AntennaElement",
                                   PointerValue(CreateObject<ThreeGppAntennaModel>()));
    }
    else
    {
        nr->SetGnbAntennaAttribute("AntennaElement",
                                   PointerValue(CreateObject<IsotropicAntennaModel>()));
    }
    nr->SetUeAntennaAttribute("NumRows", UintegerValue(uint32_t(num("ue_rows"))));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(uint32_t(num("ue_cols"))));
    nr->SetUeAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbPhyAttribute("NoiseFigure", DoubleValue(num("gnb_nf")));
    nr->SetUePhyAttribute("NoiseFigure", DoubleValue(num("ue_nf")));

    NetDeviceContainer gnbDevs = nr->InstallGnbDevice(gnbNodes, bwps);
    NetDeviceContainer ueDevs = nr->InstallUeDevice(ueNodes, bwps);
    nr->AssignStreams(NrHelper::StreamAssignmentParams{.gnbDevs = gnbDevs, .ueDevs = ueDevs});
    for (uint32_t i = 0; i < gnbDevs.GetN(); ++i)
    {
        Ptr<NrGnbPhy> phy = NrHelper::GetGnbPhy(gnbDevs.Get(i), 0);
        Ptr<UniformPlanarArray> a = ConstCast<UniformPlanarArray>(
            phy->GetSpectrumPhy()->GetAntenna()->GetObject<UniformPlanarArray>());
        double b = std::remainder(sites[i].bearing, 360.0); // ns-3 takes the bearing in [-pi, pi]
        a->SetAttribute("BearingAngle", DoubleValue(b * M_PI / 180.0));
        phy->SetAttribute("Numerology", UintegerValue(uint32_t(num("numerology"))));
        phy->SetAttribute("TxPower", DoubleValue(sites[i].power));
        phy->SetAttribute("Pattern", StringValue(p.count("pattern") ? p.at("pattern") : "F|F|F|F|F|F|F|F|F|F|"));
    }
    for (uint32_t i = 0; i < ueDevs.GetN(); ++i)
    {
        NrHelper::GetUePhy(ueDevs.Get(i), 0)->TraceConnectWithoutContext("DlDataSinr", MakeCallback(&DlSinr));
        NrHelper::GetUePhy(ueDevs.Get(i), 0)->TraceConnectWithoutContext("DlCtrlSinr", MakeCallback(&DlCtrlSinr));
    }

    auto [remoteHost, remoteAddr] = epc->SetupRemoteHost("100Gb/s", 2500, Seconds(0.0));
    InternetStackHelper internet;
    internet.Install(ueNodes);
    Ipv4InterfaceContainer ueIp = epc->AssignUeIpv4Address(ueDevs);
    // ns-3's ThreeGppPropagationLossModel stores a zero distance vector with a link's first shadow
    // fading value, so the second call sees a "displacement" of the full link length and draws a new,
    // independent value (stable from then on). The initial access would then choose cells by shadow
    // fading the rest of the run does not see; calling it twice for every link first avoids that.
    {
        Ptr<PropagationLossModel> loss =
            NrHelper::GetUePhy(ueDevs.Get(0), 0)->GetSpectrumPhy()->GetSpectrumChannel()->GetPropagationLossModel();
        for (int k = 0; k < 2; ++k)
        {
            for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
            {
                for (uint32_t g = 0; g < gnbNodes.GetN(); ++g)
                {
                    loss->CalcRxPower(0.0, gnbNodes.Get(g)->GetObject<MobilityModel>(),
                                      ueNodes.Get(i)->GetObject<MobilityModel>());
                }
            }
        }
    }
    // "pathloss_file": the received power (dBm for 0 dBm, path loss and shadowing, no antennas) of
    // every gNB at every UE from ns-3's propagation loss model, at the start (file + ".0") and the
    // end of the run, for checking the association
    auto dumpLoss = [&](const std::string& fn) {
        std::ofstream pl(fn);
        Ptr<PropagationLossModel> loss =
            NrHelper::GetUePhy(ueDevs.Get(0), 0)->GetSpectrumPhy()->GetSpectrumChannel()->GetPropagationLossModel();
        for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
        {
            Ptr<MobilityModel> um = ueNodes.Get(i)->GetObject<MobilityModel>();
            for (uint32_t g = 0; g < gnbNodes.GetN(); ++g)
            {
                pl << loss->CalcRxPower(0.0, gnbNodes.Get(g)->GetObject<MobilityModel>(), um)
                   << (g + 1 < gnbNodes.GetN() ? " " : "\n");
            }
        }
    };
    if (p.count("pathloss_file"))
    {
        dumpLoss(p.at("pathloss_file") + ".0");
    }
    // "attach propagon": the cell Propagon chose; "attach strongest": see below; "attach max_rsrp"
    // (default): 5G-LENA initial access, the strongest cell in
    // ns-3's own channel (ns-3 draws its own LOS states and shadowing, so Propagon's choice can be a
    // weak cell there)
    if (p.count("attach") && p.at("attach") == "propagon")
    {
        for (uint32_t i = 0; i < ueDevs.GetN(); ++i)
        {
            nr->AttachToGnb(ueDevs.Get(i), gnbDevs.Get(ues[i].serving));
        }
    }
    else if (p.count("attach") && p.at("attach") == "strongest")
    {
        // the strongest cell by ns-3's own path loss, shadowing and gNB element pattern (the
        // large-scale RSRP of TR 38.901 association, as in Propagon)
        Ptr<PropagationLossModel> loss =
            NrHelper::GetUePhy(ueDevs.Get(0), 0)->GetSpectrumPhy()->GetSpectrumChannel()->GetPropagationLossModel();
        for (uint32_t i = 0; i < ueDevs.GetN(); ++i)
        {
            Ptr<MobilityModel> um = ueNodes.Get(i)->GetObject<MobilityModel>();
            double best = -1e9;
            uint32_t bi = 0;
            for (uint32_t g = 0; g < gnbDevs.GetN(); ++g)
            {
                Ptr<MobilityModel> gm = gnbNodes.Get(g)->GetObject<MobilityModel>();
                Ptr<const PhasedArrayModel> a =
                    NrHelper::GetGnbPhy(gnbDevs.Get(g), 0)->GetSpectrumPhy()->GetAntenna()->GetObject<PhasedArrayModel>();
                auto f = a->GetElementFieldPattern(Angles(um->GetPosition(), gm->GetPosition()));
                double gain = 10 * std::log10(f.first * f.first + f.second * f.second + 1e-30);
                double rsrp = loss->CalcRxPower(sites[g].power, gm, um) + gain;
                if (rsrp > best)
                {
                    best = rsrp;
                    bi = g;
                }
            }
            nr->AttachToGnb(ueDevs.Get(i), gnbDevs.Get(bi));
        }
    }
    else
    {
        nr->AttachToMaxRsrpGnb(ueDevs, gnbDevs);
    }

    uint16_t port = 1234;
    double simTime = num("sim_time_s");
    double rate = num("rate_mbps") * 1e6;
    uint32_t pkt = 1400;
    ApplicationContainer servers, clients;
    UdpServerHelper sink(port);
    servers.Add(sink.Install(ueNodes));
    UdpClientHelper client;
    client.SetAttribute("MaxPackets", UintegerValue(0xFFFFFFFF));
    client.SetAttribute("PacketSize", UintegerValue(pkt));
    client.SetAttribute("Interval", TimeValue(Seconds(pkt * 8.0 / rate)));
    NrQosFlow flow(NrQosFlow::NGBR_LOW_LAT_EMBB);
    Ptr<NrQosRule> rule = Create<NrQosRule>();
    NrQosRule::PacketFilter pf;
    pf.localPortStart = port;
    pf.localPortEnd = port;
    rule->Add(pf);
    for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
    {
        client.SetAttribute("Remote", AddressValue(addressUtils::ConvertToSocketAddress(ueIp.GetAddress(i), port)));
        clients.Add(client.Install(remoteHost));
        nr->ActivateDedicatedQosFlow(ueDevs.Get(i), flow, rule);
    }
    // the UEs connect first (random access and RRC); traffic starts at app_start_s, statistics
    // after a further warmup_s, and the run ends sim_time_s after app_start_s
    double tApp = p.count("app_start_s") ? num("app_start_s") : 0.4;
    double t0 = tApp + num("warmup_s");
    simTime += tApp;
    servers.Start(Seconds(0.0));
    clients.Start(Seconds(tApp));
    clients.Stop(Seconds(simTime));
    Simulator::Schedule(Seconds(t0), []() {
        g_sinr.clear();
        g_ctrl.clear();
    });
    std::vector<uint64_t> rx0(ueNodes.GetN(), 0);
    Simulator::Schedule(Seconds(t0), [&]() {
        for (uint32_t i = 0; i < servers.GetN(); ++i)
        {
            rx0[i] = DynamicCast<UdpServer>(servers.Get(i))->GetReceived();
        }
    });
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    if (p.count("pathloss_file"))
    {
        dumpLoss(p.at("pathloss_file"));
    }

    std::ofstream out(outputFile);
    out << "# ue cell rnti serving_gnb mean_dl_sinr_db sinr_samples rx_packets throughput_mbps "
           "mean_dl_ctrl_sinr_db ctrl_samples\n";
    for (uint32_t i = 0; i < ueDevs.GetN(); ++i)
    {
        Ptr<NrUeNetDevice> d = DynamicCast<NrUeNetDevice>(ueDevs.Get(i));
        uint16_t cell = d->GetCellId();
        uint16_t rnti = d->GetRrc()->GetRnti();
        auto it = g_sinr.find((uint64_t(cell) << 16) | rnti);
        double s = (it == g_sinr.end() || it->second.second == 0) ? -999.0
                                                                   : 10 * std::log10(it->second.first / it->second.second);
        uint64_t n = it == g_sinr.end() ? 0 : it->second.second;
        uint64_t rx = DynamicCast<UdpServer>(servers.Get(i))->GetReceived() - rx0[i];
        auto ic = g_ctrl.find((uint64_t(cell) << 16) | rnti);
        double sc = (ic == g_ctrl.end() || ic->second.second == 0) ? -999.0
                                                                   : 10 * std::log10(ic->second.first / ic->second.second);
        uint64_t nc = ic == g_ctrl.end() ? 0 : ic->second.second;
        out << i << " " << cell << " " << rnti << " " << ues[i].serving << " " << s << " " << n << " " << rx << " "
            << rx * pkt * 8.0 / (simTime - t0) / 1e6 << " " << sc << " " << nc << "\n";
    }
    Simulator::Destroy();
    return 0;
}
'''
