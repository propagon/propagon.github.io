"""IMT-2030 requirements that are simulated (Report ITU-R M.2577-0 clause 7.1).

The functions build the test environments of M.2577-0 Table 5 from
:func:`propagon.imt2030.configuration`, simulate them and return ``{requirement
id: dict(value, how, inputs, samples, interval)}`` for
:class:`~propagon.imt2030.Evaluation`:

* :func:`spectral_efficiency`: average and 5th percentile spectral efficiency,
  downlink with the multi-user MIMO simulator of
  :mod:`propagon.system.imt2020_se`, uplink with
  :class:`~propagon.imt2030.UplinkMIMO`;
* :func:`uplink_sinr`: the distribution of the uplink SINR per receive chain,
  the input of the link-level steps;
* :func:`mobility`: median SINR, then the coded link (LDPC, estimated channel,
  HARQ) at the speed of the mobility class;
* :func:`reliability`: 5th percentile SINR, then the error rate of a 32-byte
  packet within 1 ms over many fading states;
* :func:`connection_density`: both methods of clause 7.1.3;
* :func:`composite`: immersive video traffic in both directions, share of
  satisfied users;
* :func:`energy_loaded`: network and device energy at light load;
* :func:`positioning`: round-trip times to the base stations with the
  absolute time of arrival of Table A-18;
* :func:`sensing_uma` and :func:`sensing_factory`: monostatic sensing of small
  drones and of vehicles or people on a factory floor.

``interval`` is a 95 % confidence interval: over the drops when there are at
least three, else a bootstrap over users or cells."""
from __future__ import annotations

import math
import time
from functools import lru_cache

import numpy as np

from .candidate import Candidate, nr_reference
from .spec import configuration
from .uplink import UplinkMIMO

__all__ = ["ANTENNAS", "case", "interval", "spectral_efficiency", "uplink_user_rate", "uplink_sinr", "mobility", "reliability",
           "connection_density", "composite", "energy_loaded", "positioning", "sensing_uma",
           "sensing_factory"]

#: Reference antennas per test configuration: base station ``bs`` (M, N, P)
#: elements in ``txru`` (vertical, horizontal) sub-arrays per polarization,
#: ``spacing`` (horizontal, vertical) in wavelengths, ``tilt`` (zenith
#: degrees); phone ``ue`` (M, N, P). They stay within the limits of M.2577-0
#: Table 5 (:func:`case` checks that).
ANTENNAS = {
    "InH-IC/A": dict(bs=(4, 8, 2), txru=(4, 8), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
    "InH-IC/B": dict(bs=(4, 8, 2), txru=(4, 8), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
    "DU-IC/A": dict(bs=(16, 8, 2), txru=(8, 8), spacing=(0.5, 0.8), tilt=105.0, ue=(1, 2, 2)),
    "DU-IC/B": dict(bs=(16, 8, 2), txru=(8, 8), spacing=(0.5, 0.8), tilt=105.0, ue=(1, 2, 2)),
    "RU-IC/A": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=100.0, ue=(1, 1, 2)),
    "RU-IC/B": dict(bs=(16, 8, 2), txru=(4, 8), spacing=(0.5, 0.8), tilt=100.0, ue=(1, 2, 2)),
    "RU-IC/C": dict(bs=(16, 8, 2), txru=(8, 8), spacing=(0.5, 0.8), tilt=100.0, ue=(1, 2, 2)),
    "RU-IC/D": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=96.0, ue=(1, 1, 2)),
    "UMa-MC/A": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=99.0, ue=(1, 1, 1)),
    "UMa-MC/B": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=93.0, ue=(1, 1, 1)),
    "InF-HRLLC/A": dict(bs=(4, 4, 2), txru=(4, 4), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
    "InF-HRLLC/B": dict(bs=(4, 8, 2), txru=(4, 8), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
}

_BASE = {"InH-IC": "InH-A-12", "DU-IC": "DenseUrban-A", "RU-IC": "Rural-B", "UMa-MC": "UMa-mMTC-A",
         "InF-HRLLC": "InH-A-12"}
_CHANNEL = {"RU-IC/D": "RMa-LMLC"}
# transmit power control of the uplink: P0 per 15 kHz resource block (dBm) and alpha (evaluator's choice)
_POWER = {"InH-IC": (-60.0, 0.6), "DU-IC": (-80.0, 0.8), "RU-IC": (-95.0, 0.9), "UMa-MC": (-90.0, 0.8),
          "InF-HRLLC": (-60.0, 0.6)}
# sites whose links to a user have explicit fading in the spectral efficiency runs. A receiver with many antennas
# suppresses an interferer whose channel is explicit, but not one that is added as noise: with 3 sites the uplink came
# out 40 % (all 12 TRxPs of the indoor hall explicit) and 15 % (7 of 19 dense urban sites, the same as with all) too low
_SITES = {"InH-IC": 12, "DU-IC": 7, "RU-IC": 7}
HALL = (300.0, 150.0, 10.0)                                          # M.2577-0 clause 8.3.5
#: grants of the connection density simulation: one resource block of 180 kHz for each device in turn, which a 32-byte
#: message fills at a high SINR
MESSAGE_GRANT = dict(scs=15e3, n_prb=10, prb_per_rbg=1, scheduler="rr")
MARGIN = 0.06            # uplink resources for control channels and sounding (share of the uplink slots)


# --------------------------------------------------------------------------- #
# test environments
# --------------------------------------------------------------------------- #

def case(environment: str, config: str = "A", candidate: Candidate | None = None, speed_kmh: float | None = None) -> dict:
    """The simulation case of a test configuration: layout, carrier, powers,
    noise figures, user drop and speeds of M.2577-0 Table 5 with the
    candidate's antennas (or :data:`ANTENNAS`). ``speed_kmh`` moves every
    user at that speed (mobility evaluation)."""
    from ..system.imt2020 import CASES
    q = configuration(environment, config)
    name = f"{environment}/{config}"
    ant = dict(ANTENNAS.get(name, {}))
    ant.update((candidate or nr_reference()).antennas.get(name, {}))
    ant = {k: tuple(v) if isinstance(v, list) else v for k, v in ant.items()}
    if not ant:
        raise ValueError(f"no reference antennas for {name}: this configuration is not bundled, describe the "
                         "antennas in the candidate")
    for k, most, what in ((ant["bs"], q["bs_elements_max"], "base station"), (ant["ue"], q["ue_tx_max"], "phone")):
        if math.prod(k) > most:
            raise ValueError(f"{name}: {math.prod(k)} {what} antenna elements, at most {most} are allowed")
    c = dict(CASES[_BASE[environment]])
    c.update(name=name, fc=q["fc"], h_bs=q["h_bs"], isd=q["isd"], bs_nf=q["bs_nf"], ue_nf=q["ue_nf"],
             beams=None, bandwidth=20e6 if "20" in q["power_dbm"] else 10e6,
             power_dbm=q["power_dbm"].get("20", q["power_dbm"].get("10")), p_max_dbm=q["ue_power_dbm"],
             **{k: ant[k] for k in ("bs", "txru", "spacing", "tilt", "ue")})
    if ant["ue"][2] == 1:
        c["ue_pol"] = "V"
    if name in _CHANNEL:
        c["scenario"] = _CHANNEL[name]
    d = dict(c["drop"], h_ut=q["h_ue"])
    if environment not in ("InH-IC", "InF-HRLLC"):
        out = q["outdoor"] + q["in_car"]
        d.update(indoor=q["indoor"], in_car=q["in_car"] / out if out else 0.0, high_loss=q["high_loss"],
                 floors=tuple(q["floors"]))
    d["speed_kmh"] = (float(speed_kmh),) * 3 if speed_kmh else tuple(q["speed_kmh"])
    c["drop"] = d
    c["environment"], c["config"] = environment, config
    if environment == "InF-HRLLC":
        c["scenario"] = "InF-SH-300x150"
    return c


def _network(c: dict):
    from ..system.imt2020 import _port0_array, network_imt2020
    if c["environment"] != "InF-HRLLC":
        return network_imt2020(c)
    from ..system.network import DropRule, Network
    net = Network.indoor(HALL[0], HALL[1], c["isd"], n_x=6, n_y=3, h_bs=c["h_bs"], sectors=1, scenario=c["scenario"],
                         fc=c["fc"], bandwidth=c["bandwidth"], power_dbm=c["power_dbm"], antenna=_port0_array(c),
                         ue_rule=DropRule(**c["drop"]))
    for cell in net.cells:
        cell.downtilt, cell.noise_figure_db = c["downtilt"], c["bs_nf"]
    net.ue_noise_figure_db, net.ue_antenna_gain_db = c["ue_nf"], 0.0
    return net


def _drops(c: dict, drops: int, per_trxp: int, seed: int):
    """Link budgets of independent user drops."""
    from ..system.budget import link_budget
    net = _network(c)
    for j in range(int(drops)):
        rng = np.random.default_rng([int(seed), j])
        yield link_budget(net, net.drop_ues(per_trxp, rng=rng), association="coupling", rng=rng)


def interval(samples, statistic=np.mean, seed: int = 0, level: float = 0.95, draws: int = 400) -> list:
    """Bootstrap confidence interval of ``statistic`` over ``samples``."""
    x = np.asarray(samples, float)
    if x.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    v = np.array([statistic(x[rng.integers(0, x.size, x.size)]) for _ in range(draws)])
    a = 50.0 * (1.0 - level)
    return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def _p5(x):
    return float(np.percentile(x, 5))


# --------------------------------------------------------------------------- #
# spectral efficiency
# --------------------------------------------------------------------------- #

def uplink_factor(dmrs_re_per_prb: float, frame: str = "DDDSU", special=(10, 2, 2), n_prb: int = 51,
                  scs: float = 30e3, bandwidth: float = 20e6, margin: float = MARGIN) -> float:
    """Spectral efficiency per bit and data resource element of the uplink
    slots: demodulation reference signals, ``margin`` for control channels
    and sounding, the unused uplink symbols and half the guard symbols of the
    S slots, guard band and cyclic prefix. The effective bandwidth is that of
    the uplink symbols, as in 3GPP TR 37.910."""
    f = frame.upper()
    used = 14 * f.count("U")
    if not used:
        raise ValueError("the frame has no uplink slot")
    span = used + f.count("S") * (special[2] + special[1] / 2)
    return used / span * (168 - dmrs_re_per_prb) / 168 * (1 - margin) * n_prb * 12 * scs / bandwidth * 14 / 15


def _uplink(c, lb, seed, **kw):
    from ..system.imt2020 import bs_array_imt2020, ue_array_imt2020
    p0, alpha = _POWER[c["environment"]]
    args = dict(p0_dbm=p0, alpha=alpha, p_max_dbm=c["p_max_dbm"], max_rank=min(2, math.prod(c["ue"])))
    args.update(kw)
    return UplinkMIMO(lb, bs_antenna=bs_array_imt2020(c)[0], ue_antenna=ue_array_imt2020(c), seed=seed, **args).run()


def spectral_efficiency(environment: str = "DU-IC", config: str = "A", direction: str = "DL",
                        candidate: Candidate | None = None, drops: int = 1, seed: int = 0, slots: int | None = None,
                        ues_per_trxp: int = 10, **kw) -> dict:
    """Average and 5th percentile user spectral efficiency (clauses 7.1.1 and
    7.1.2), both from the same runs with full buffers and 10 users per TRxP
    over 20 MHz. ``slots``: counted slots per drop (default 300 in the
    downlink, 40 uplink slots). Other keywords go to
    :func:`propagon.system.evaluate_se` or :class:`UplinkMIMO`."""
    cand = candidate or nr_reference()
    c = case(environment, config, cand)
    t0 = time.time()
    if direction == "DL":
        from ..system.imt2020_se import evaluate_se
        s = dict(bandwidth=20e6, n_prb=51, scs=30e3, frame=cand.frame, special=cand.special,
                 calibration="Rural-C" if c["name"] == "RU-IC/D" else _BASE[environment], power_dbm=c["power_dbm"], bs=c["bs"], spacing=c["spacing"],
                 txru=c["txru"], tilt=c["tilt"], ue=c["ue"], speed_kmh=c["drop"]["speed_kmh"], name=c["name"],
                 fc=c["fc"], h_bs=c["h_bs"], bs_nf=c["bs_nf"], ue_nf=c["ue_nf"],
                 max_layers=min(16, 2 * math.prod(c["txru"])), su_max_rank=min(4, math.prod(c["ue"])),
                 drop={k: v for k, v in c["drop"].items() if k != "speed_kmh"})
        if environment != "InH-IC":
            s["isd"] = c["isd"]
        # outdoors 3 sites, as in the comparison with the companies; 7 raised the average by about 5 % with 32 ports
        kw.setdefault("n_sites", 12 if environment == "InH-IC" else 3)
        # sounding without interference from other cells: the assumption with which the simulator comes closest to the
        # companies' IMT-2020 results (docs/system.md); "all" (every other cell sounds on the same resources) costs
        # 10 to 20 % of the dense urban average
        kw.setdefault("srs_interference", "none")
        r = evaluate_se(s, drops=drops, n_slots=slots or 300, seed=seed, ues_per_trxp=ues_per_trxp, release=19, **kw)
        per_drop, user = r.cell_se, r.user_se
        cells = None
        inputs = dict(overhead=r.overhead, mean_layers=r.info["mean_layers"], initial_bler=r.info["initial_bler"],
                      sounding_interference=kw["srs_interference"])
        how = "System simulation, downlink multi-user MIMO with channel sounding"
    elif direction == "UL":
        per_drop, user, cells, runs = [], [], [], []
        chains = 2 * math.prod(c["txru"])
        mu = dict(max_layers=min(12, chains // 2), max_rank=1 if math.prod(c["ue"]) <= 2 else 2, snapshots=2,
                  slots=(slots or 40) // 2, warmup=16, n_sites=_SITES[environment])
        mu.update(kw)
        for j, lb in enumerate(_drops(c, drops, ues_per_trxp, seed)):
            u = _uplink(c, lb, seed + 1000 + j, **mu)
            f = uplink_factor(u.dmrs_re_per_prb, cand.frame, cand.special)
            per_drop.append(float(u.cell_bits.mean() * f))
            cells.append(u.cell_bits * f)
            user.append(u.user_bits * f)
            runs.append(u)
        user, cells, per_drop = np.concatenate(user), np.concatenate(cells), np.array(per_drop)
        inputs = dict(overhead=1 - f / (51 * 12 * 30e3 / 20e6 * 14 / 15), mean_layers=float(np.mean([u.mean_layers for u in runs])),
                      initial_bler=float(np.mean([u.bler for u in runs])),
                      interference_over_noise_db=float(np.mean([u.iot_db for u in runs])))
        how = "System simulation, uplink multi-user MIMO with power control and interference rejection"
    else:
        raise ValueError("direction must be 'DL' or 'UL'")
    inputs.update(configuration=c["name"], fc_ghz=c["fc"] / 1e9, receive_chains=2 * math.prod(c["txru"]), drops=int(drops),
                  users=int(user.size), seconds=round(time.time() - t0, 1), seed=int(seed))
    over = per_drop if len(per_drop) > 2 or cells is None else cells
    env = "RU-IC-D" if (environment, config) == ("RU-IC", "D") else environment
    return {f"average_se/{env}/{direction}": dict(value=float(np.mean(per_drop)), how=how, inputs=inputs,
                                                 interval=interval(over), samples=np.asarray(over).tolist()),
            f"p5_se/{env}/{direction}": dict(value=_p5(user), how=how, inputs=inputs, interval=interval(user, _p5),
                                            samples=np.sort(user).tolist())}


def uplink_user_rate(config: str = "A", candidate: Candidate | None = None, bandwidth_hz: float | None = None,
                     drops: int = 1, seed: int = 0, slots: int = 40, **kw) -> dict:
    """5th percentile uplink user data rate (clause 7.1.10): the dense urban
    simulation of :func:`spectral_efficiency` over a wider carrier
    (``bandwidth_hz``, default the candidate's first carrier), with the
    phone's power spread over what it is granted. The rate counts all the
    time, the downlink slots of the frame included."""
    from ..system.imt2030 import peak_rate
    cand = candidate or nr_reference()
    c = case("DU-IC", config, cand)
    x = cand.carriers[0]
    bw = float(bandwidth_hz or x["bandwidth_hz"])
    n_prb = peak_rate(1, 2, bw, x["scs_hz"], "UL", x["fr"])["n_prb"]
    frame = cand.frame.upper()
    mu = dict(max_layers=min(12, math.prod(c["txru"])), snapshots=2, slots=max(1, slots // 2), warmup=16,
              n_sites=_SITES["DU-IC"], n_prb=int(n_prb), scs=float(x["scs_hz"]), prb_per_rbg=max(4, int(round(n_prb / 17))))
    mu.update(kw)
    rate = []
    for j, lb in enumerate(_drops(c, drops, 10, seed)):
        u = _uplink(c, lb, seed + 1000 + j, **mu)
        re_per_s = n_prb * (168 - u.dmrs_re_per_prb) * (1 - MARGIN) * x["scs_hz"] / 15e3 * 1e3
        rate.append(u.user_bits * re_per_s * frame.count("U") / len(frame) / 1e6)
    rate = np.concatenate(rate)
    return {"user_data_rate/DU-IC/UL": dict(
        value=_p5(rate), how="System simulation, uplink multi-user MIMO, over all slots of the frame",
        inputs=dict(configuration=c["name"], bandwidth_mhz=bw / 1e6, frame=frame, uplink_share=frame.count("U") / len(frame),
                    median_mbps=float(np.median(rate)), users=int(rate.size), drops=int(drops), seed=int(seed)),
        interval=interval(rate, _p5), samples=np.sort(rate).tolist())}


# --------------------------------------------------------------------------- #
# SINR distribution and link-level steps
# --------------------------------------------------------------------------- #

def uplink_sinr(environment: str, config: str = "A", candidate: Candidate | None = None, drops: int = 1,
                seed: int = 0, speed_kmh: float | None = None, **kw) -> dict:
    """Full-buffer uplink simulation with one user per resource block group:
    ``sinr_db`` (sorted, per receive chain, all users), ``prb`` (mean number
    of resource blocks per user), ``iot_db``, ``chains``."""
    c = case(environment, config, candidate, speed_kmh)
    args = dict(max_users=1, max_layers=1, max_rank=1, snapshots=2, slots=10, warmup=20, covariance_re=math.inf)
    args.update(kw)
    x, prb, iot = [], [], []
    for j, lb in enumerate(_drops(c, drops, 10, seed)):
        u = _uplink(c, lb, seed + 1000 + j, **args)
        on = u.activity > 0
        x.append(u.sinr_rx_db[on])
        prb.append(u.share[on] * u.info["rbg"] * args.get("prb_per_rbg", 4))
        iot.append(u.iot_db)
    return dict(sinr_db=np.sort(np.concatenate(x)), prb=float(np.mean(np.concatenate(prb))), iot_db=float(np.mean(iot)),
                chains=2 * math.prod(c["txru"]), case=c)


#: distance (m) and antenna heights at which distance dependent parameters are read
CENTRE = {"InH-IC": (10.0, 1.5, 3.0), "DU-IC": (100.0, 1.5, 25.0), "RU-IC": (866.0, 1.5, 35.0),
          "UMa-MC": (250.0, 1.5, 25.0), "InF-HRLLC": (25.0, 1.5, 8.0)}
# M.2577-0 Table 7: CDL-i and CDL-iii (no line of sight), CDL-iv and CDL-v (line of sight) are CDL-A, -C, -D, -E of
# TR 38.901 (propagon.imt2030.compare_channel_tables checks them)
_PROFILE = {"InH-IC": ("A", "D"), "InF-HRLLC": ("A", "D"), "DU-IC": ("C", "E"), "RU-IC": ("C", "E"),
            "UMa-MC": ("C", "E")}


def _medians(environment: str, fc: float, los: bool) -> dict:
    """Median large-scale parameters of the environment (lg of seconds and
    degrees), from Propagon's TR 38.901 scenario."""
    from ..system.budget import resolve_scenario
    sc = resolve_scenario({"InH-IC": "InH", "DU-IC": "UMa", "RU-IC": "RMa", "UMa-MC": "UMa",
                           "InF-HRLLC": "InF-SH-300x150"}[environment], 19)
    d = CENTRE[environment]
    return sc.params("LOS" if los else "NLOS", fc / 1e9, d[0], d[1], d[2]).mu


@lru_cache(maxsize=None)
def _link_model(environment: str, fc: float, los: bool):
    """The environment's clustered delay line of M.2577-0 Table 7, scaled to
    the median delay and angular spreads. A spread that no scaling reaches
    (the line-of-sight models of 3GPP TR 38.901 Table 7.7.5.1-1) stays as
    tabulated."""
    from ..cdl import cdl
    mu = _medians(environment, fc, los)
    m = cdl(_PROFILE[environment][int(los)], delay_spread=10 ** float(mu["DS"]))
    for k in ("asd", "asa", "zsd", "zsa"):
        try:
            m = m.scale_angles(keep_los=True, **{k: 10 ** float(mu[k.upper()])})
        except ValueError:
            pass
    return m


def _link_channel(c: dict, times, speed_kmh: float, los: bool, rng):
    """Uplink channel of the link-level steps: the downlink of the clustered
    delay line with a moving phone, reversed by reciprocity. The receive
    chains are omnidirectional, spaced like the base station's sub-arrays,
    whose gain is already part of the system-level SINR."""
    from ..antenna import AntennaArray
    from ..system.imt2020 import ue_array_imt2020
    (M, N, P), (m, n), (dh, dv) = c["bs"], c["txru"], c["spacing"]
    bs = AntennaArray(m, n, "X" if P == 2 else "V", "omni", v_spacing=dv * M / m, h_spacing=dh * N / n)
    ch = _link_model(c["environment"], c["fc"], bool(los)).channel(
        c["fc"], bs, ue_array_imt2020(c), speed=speed_kmh / 3.6, direction=(float(rng.uniform(0, 360)), 90.0), times=times, rng=rng)
    ch.coeff = np.swapaxes(ch.coeff, 1, 2)
    return ch


def mobility(environment: str = "RU-IC", speed_kmh: float = 120.0, config: str = "A",
             candidate: Candidate | None = None, los: bool = False, drops: int = 1, seed: int = 0,
             link_slots: int = 60, link_drops: int = 3, max_rank: int = 2, sinr: dict | None = None) -> dict:
    """Mobility (clause 7.1.4). Step 1 and 2: median uplink SINR of the
    full-buffer simulation at ``speed_kmh`` (or pass ``sinr`` of
    :func:`uplink_sinr`). Step 3: a coded 10 MHz uplink at that SINR over
    ``link_drops`` channels of ``link_slots`` slots, with LDPC, channel
    estimation from the reference signals, link adaptation and up to four
    HARQ transmissions. The value is the data rate over the 10 MHz channel
    (every slot an uplink slot); it counts only if fewer than 1 % of the
    packets stay lost. Phase noise is not modelled (carriers up to 7 GHz)."""
    from ..link.adaptation import run_adaptive
    from ..link.dmrs import DMRSConfig, SharedChannel
    from ..link.numerology import Carrier
    from ..link.precoding import CSIConfig
    x = sinr or uplink_sinr(environment, config, candidate, drops, seed, speed_kmh, max_layers=max_rank,
                            max_rank=max_rank)
    c = x["case"]
    snr = float(np.median(x["sinr_db"]))
    doppler = speed_kmh / 3.6 * c["fc"] / 299792458.0
    carrier = Carrier(scs_khz=30, bandwidth_mhz=10)
    rank = max_rank if doppler < 500 else 1                          # high speed: one layer
    # reference signals 9, 5 or 3 symbols apart: at least six of them per period of the largest Doppler shift
    dmrs = DMRSConfig(additional_position=1 if doppler < 500 else 2 if doppler < 900 else 3)
    slot = 0.5e-3
    rates, lost, blocks = [], 0.0, 0
    for j in range(int(link_drops)):
        rng = np.random.default_rng([int(seed), 77, j])
        t = np.arange(4 * (link_slots + 20)) * slot / 4
        ch = _link_channel(c, t, speed_kmh, los, rng)
        r = run_adaptive(carrier, ch, snr, link_slots, estimator="lmmse", max_rank=rank, cqi_table="table2",
                         pdsch=SharedChannel(ports=tuple(range(rank)), dmrs=dmrs), csi=CSIConfig(codebook="svd"),
                         rng=int(rng.integers(1 << 31)))
        rates.append(r.throughput_mbps / 10.0)
        lost += r.residual_bler * r.n_tb
        blocks += r.n_tb
    per = lost / max(blocks, 1)
    v = float(np.mean(rates))
    inputs = dict(configuration=c["name"], speed_kmh=float(speed_kmh), median_sinr_db=snr, residual_error=per,
                  packets=int(blocks), rate_over_10_mhz=v, line_of_sight=bool(los), doppler_hz=doppler,
                  layers=int(rank), receive_chains=x["chains"], delay_spread_ns=1e9 * 10 ** float(_medians(environment, c["fc"], los)["DS"]))
    return {f"mobility/{environment}/UL/{speed_kmh:g}": dict(
        value=v if per < 0.01 else 0.0, how="Uplink system simulation, then the coded link at the median SINR",
        inputs=inputs, samples=rates, interval=interval(rates))}


class _Fading:
    """Sum over the receive chains of the channel gain of single-layer uplink
    packets from the phone's best antenna, relative to the mean gain of one
    chain over all states, for random states of the environment's clustered
    delay line: ``gain`` (states, PRB)."""

    def __init__(self, c, n_prb, los=False, states=200, seed=0, scs=30e3, speed_kmh=3.0):
        f = (np.arange(n_prb) - (n_prb - 1) / 2) * 12 * scs
        out, mean = [], 0.0
        for j in range(int(states)):
            ch = _link_channel(c, np.zeros(1), speed_kmh, los, np.random.default_rng([int(seed), 99, j]))
            tau = np.asarray(ch.delays, float).reshape(-1)[:ch.coeff.shape[-1]]
            h = ch.coeff[0] @ np.exp(-2j * np.pi * np.outer(tau, f))                # (chains, phone antennas, PRB)
            g = np.abs(h) ** 2
            out.append(g.sum(0)[int(g.sum((0, 2)).argmax())])
            mean += float((np.abs(ch.coeff[0]) ** 2).sum(-1).mean()) / int(states)
        self.gain = np.array(out) / mean
        self.chains = ch.coeff.shape[1]

    def estimated(self, s, k=1, dmrs_re: float = 12.0):
        """SINR after soft combining of ``k`` transmissions, from the SINR
        ``s`` of one transmission after maximum ratio combining with a known
        channel. The channel estimate adds noise: least squares over a delay
        window of one cyclic prefix, from ``dmrs_re`` reference elements per
        resource block in each of the ``k`` transmissions."""
        g = dmrs_re * k / (12 * 144 / 2048)
        return k * s / (1.0 + (1.0 + self.chains / np.maximum(s, 1e-12)) / g)


def _wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, m - h), min(1.0, m + h)]


def reliability(environment: str = "InF-HRLLC", config: str = "A", candidate: Candidate | None = None,
                los: bool = False, drops: int = 1, seed: int = 0, states: int = 1000, packet_bytes: int = 32,
                deadline_ms: float = 1.0, sinr: dict | None = None) -> dict:
    """Reliability (clause 7.1.5) in the uplink. Steps 1 and 2: 5th percentile
    SINR of the full-buffer simulation. Step 3: a packet of ``packet_bytes``
    in mini-slots of the candidate's latency configuration; as many
    transmissions as finish within ``deadline_ms`` even for the worst arrival
    time, with soft combining. The error probability is the mean of the
    calibrated block error curve over ``states`` fading states, which
    resolves errors far below 1/states."""
    from ..link.abstraction import system_abstraction
    from ..stack.latency import latency_samples
    cand = candidate or nr_reference()
    x = sinr or uplink_sinr(environment, config, cand, drops, seed)
    c = x["case"]
    snr = _p5(x["sinr_db"])
    lat = {k: v for k, v in cand.latency.items() if k != "p"}
    symbols = int(lat.get("symbols", 14))
    n_tx = 0
    worst = float("nan")
    for k in (1, 2, 3):
        w = 1e3 * float(np.max(latency_samples("UL", transmissions=k, **lat)))
        if w > deadline_ms:
            break
        n_tx, worst = k, w
    n_prb = max(1, int(round(x["prb"])))
    ab = system_abstraction(table=3, n_symb=symbols, n_dmrs_prb=6)
    fad = _Fading(c, n_prb, los, states, seed)
    s = 10 ** (snr / 10) * fad.gain
    best = None
    for m in range(len(ab.mcs)):
        tb = ab.tbs(m, n_prb)
        if tb < 8 * packet_bytes or n_tx == 0:
            continue
        qm = ab.mcs[m].qm
        eff = fad.estimated(np.array([ab.effective_sinr(v, qm) for v in s]), n_tx, 6)
        pe = np.asarray(ab.bler(eff, m, tb, ab.n_re(n_prb)), float)
        if best is None or pe.mean() < best[0]:
            best = (max(float(pe.mean()), 1e-9), m, tb, pe)                             # the curve is not trusted below
    if best is None:
        raise ValueError("the packet does not fit into the allocation or the deadline")
    pe = best[3]
    return {f"reliability/{environment}": dict(
        value=1.0 - best[0], how="Uplink system simulation, then the packet error rate at the 5th percentile SINR (1e-9 stands "
                                "for anything below)",
        inputs=dict(configuration=c["name"], sinr_p5_db=snr, packet_bytes=int(packet_bytes), resource_blocks=n_prb,
                    transmissions=n_tx, worst_latency_ms=worst, mcs=int(best[1]), error_probability=best[0],
                    fading_states=int(states), line_of_sight=bool(los), receive_chains=fad.chains),
        interval=[1.0 - q for q in interval(pe)[::-1]], samples=np.sort(1.0 - pe).tolist())}


# --------------------------------------------------------------------------- #
# connection density
# --------------------------------------------------------------------------- #

def _message_rates(c, x, scs, states, seed, transmissions: int = 32):
    """Achievable rate (bit/s) at every percentile 1 to 99 of the SINR for the
    mean allocation: the best modulation and code rate, repeated with soft
    combining and a joint channel estimate until the block arrives, at most
    ``transmissions`` times; a block that is still lost then starts again."""
    from ..link.abstraction import system_abstraction
    n_prb = max(1, int(round(x["prb"])))
    ab = system_abstraction(table=3, n_symb=14, n_dmrs_prb=12)
    fad = _Fading(c, n_prb, False, states, seed, scs)
    slot = 1e-3 * 15e3 / scs
    snr = np.percentile(x["sinr_db"], np.arange(1, 100))
    rate = np.zeros(99)
    n_re = ab.n_re(n_prb)
    k = np.arange(1, transmissions + 1)[:, None]
    for i, v in enumerate(snr):
        s = 10 ** (v / 10) * fad.gain
        eff = {q: fad.estimated(np.array([ab.effective_sinr(y, q) for y in s]), k) for q in {m.qm for m in ab.mcs}}
        for m in range(len(ab.mcs)):
            e = eff[ab.mcs[m].qm]
            wrong = np.asarray(ab.bler(e.ravel(), m, ab.tbs(m, n_prb), n_re), float).reshape(e.shape).mean(axis=1)
            rate[i] = max(rate[i], ab.tbs(m, n_prb) * (1 - wrong[-1]) / ((1 + wrong[:-1].sum()) * slot))
    return snr, rate, n_prb


def connection_density(config: str = "A", candidate: Candidate | None = None, method: str = "full-buffer",
                       interarrival_s: float = 7200.0, bandwidth_hz: float = 10e6, overhead: float = 0.2,
                       drops: int = 1, seed: int = 0, states: int = 200, sinr: dict | None = None) -> dict:
    """Connection density (clause 7.1.3) for 32-byte messages every
    ``interarrival_s`` seconds per device.

    ``method="full-buffer"``: SINR distribution of the full-buffer uplink, the
    link rate at each percentile, then the number of devices whose mean
    demand fills ``bandwidth_hz``; the 99th percentile of the transmission
    delay must stay below 10 s. ``method="messages"``: Poisson messages wait
    for one of the parallel channels of a TRxP; the number of devices grows
    until 1 % of the messages need longer than 10 s (tested up to 100 times
    the requirement). ``overhead``: share of the band for random access,
    control and synchronization, an assumption of this evaluation."""
    import heapq
    c = case("UMa-MC", config, candidate)
    q = configuration("UMa-MC", config)
    if bandwidth_hz > q["bandwidth_max"]:
        raise ValueError(f"at most {q['bandwidth_max'] / 1e6:g} MHz in configuration {config}")
    scs = 15e3
    x = sinr or uplink_sinr("UMa-MC", config, candidate, drops, seed, **MESSAGE_GRANT)
    snr, rate, n_prb = _message_rates(c, x, scs, states, seed)
    bits, area = 8 * q["message"]["bytes"], c["isd"] ** 2 * math.sqrt(3) / 6
    w_user = n_prb * 12 * scs
    w = bandwidth_hz * (1.0 - overhead)
    with np.errstate(divide="ignore"):
        delay = np.where(rate > 0, bits / np.maximum(rate, 1e-9), np.inf)
    slot = 1e-3
    air = np.maximum(np.ceil(delay / slot) * slot, slot)                             # whole slots
    inputs = dict(configuration=c["name"], interarrival_s=float(interarrival_s), bandwidth_mhz=bandwidth_hz / 1e6,
                  overhead=overhead, user_bandwidth_khz=w_user / 1e3, median_sinr_db=float(np.median(snr)),
                  p1_sinr_db=float(snr[0]), trxp_area_km2=area / 1e6)
    if method == "full-buffer":
        d99 = float(np.sort(air)[-1])
        need = air / interarrival_s * w_user                                         # Hz per device
        n = w / float(np.mean(np.sort(need)[:98])) if d99 <= 10.0 else 0.0           # best 99 %
        inputs.update(delay_p99_s=d99)
        how = "Full-buffer uplink simulation, then the link rate per SINR percentile"
    elif method == "messages":
        channels = max(1, int(w // w_user))
        rng = np.random.default_rng([int(seed), 5])
        n, outage = 0.0, 0.0
        for factor in (1, 2, 5, 10, 20, 50, 100):
            dev = factor * 1e6 * area / 1e6
            t = np.sort(rng.uniform(0, 60.0, rng.poisson(60.0 * dev / interarrival_s)))
            free = [0.0] * channels
            late = 0
            for a, d in zip(t, air[rng.integers(0, 99, t.size)]):
                start = max(a, heapq.heappop(free))
                late += start + d - a > 10.0
                heapq.heappush(free, start + min(d, 10.0))
            out = late / max(t.size, 1)
            if out > 0.01:
                break
            n, outage = dev, out
        inputs.update(outage=float(outage), channels=channels, tested_up_to_per_km2=100e6)
        how = "Messages in a queue per TRxP, with the link rates over the SINR of the full-buffer uplink simulation"
    else:
        raise ValueError("method must be 'full-buffer' or 'messages'")
    inputs["connections_per_hz"] = n / bandwidth_hz
    return {"connection_density/UMa-MC/UL": dict(value=n / (area / 1e6), how=how, inputs=inputs,
                                                 samples=rate.tolist())}


# --------------------------------------------------------------------------- #
# traffic: composite requirement and energy
# --------------------------------------------------------------------------- #

def _traffic_run(c, per_trxp, packets, frame, special, n_slots, seed, n_prb=273, scheduler="pf"):
    """100 MHz TDD network with packets in both directions."""
    from ..system.duplex_sim import DuplexSimulation, FrameConfig
    from ..system.fading import NetworkChannel
    from ..system.imt2020 import bs_array_imt2020, ue_array_imt2020
    c = dict(c, bandwidth=100e6, power_dbm=c["power_dbm"] + 10 * math.log10(100e6 / c["bandwidth"]))
    lb = next(_drops(c, 1, per_trxp, seed))
    p0, alpha = _POWER[c["environment"]]
    ue = ue_array_imt2020(c)
    ch = NetworkChannel(lb, n_sites=3, ue_antenna=ue, bs_antenna=bs_array_imt2020(c)[0], scs=30e3, n_prb=n_prb, seed=seed)
    sim = DuplexSimulation(lb, frame=FrameConfig.tdd(frame, special=special), traffic=packets(len(lb.ues)),
                           n_slots=n_slots, scs=30e3, n_prb=n_prb, seed=seed, channel=ch, ue_antenna=ue,
                           p0_dbm=p0, alpha=alpha, p_max_dbm=c["p_max_dbm"], scheduler=scheduler)
    return sim.run(), lb


def video_traffic(n_users: int, duration_s: float, rates_mbps=(30.0, 10.0), fps: float = 60.0, seed: int = 0):
    """One frame per direction every 1/``fps`` s with a random phase per user;
    the frame size is rate / fps (clause 7.1.9)."""
    from ..system.traffic import Packets
    rng = np.random.default_rng([int(seed), 13])
    parts = []
    for rate, d in zip(rates_mbps, ("DL", "UL")):
        n = int(duration_s * fps)
        t = (rng.random((n_users, 1)) + np.arange(n)[None]) / fps
        ue = np.repeat(np.arange(n_users), n)
        t = t.reshape(-1)
        parts.append(Packets(ue, t, np.full(t.size, rate * 1e6 / fps), np.full(t.size, np.inf),
                             np.zeros(t.size, int), [f"video {d}"], d))
    return Packets.concat(parts)


def composite(config: str = "A", candidate: Candidate | None = None, users=(6, 4, 2), frame: str = "DDDSU",
              special=(10, 2, 2), duration_s: float = 1.0, warmup_s: float = 0.1, latency_ms=(10.0, 30.0),
              scheduler: str = "pf", seed: int = 0) -> dict:
    """Composite requirement (clause 7.1.9, non-full buffer method): 30 Mbit/s
    down and 10 Mbit/s up of 60 frames per second video over 100 MHz TDD. A
    user is satisfied when 99 % of its frames arrive within 10 ms (down) and
    30 ms (up); frames of the first ``warmup_s`` seconds, in which the link
    adaptation settles, do not count. ``users``: loads per TRxP, tried from
    the highest until 90 % of the users are satisfied; that load is the
    value of the ``users`` item (0 when none is). The other items describe
    the first load tried, as what 90 % of its users reach: the share of
    frames in time, the 99th percentile of the latency (a frame that never
    arrives counts until the end of the run) and the rate that arrives in
    time (the offered rate when at least 99 % of the frames do).
    ``scheduler``: ``"pf"``, ``"rr"`` or ``"max-rate"``."""
    c = case("DU-IC", config, candidate)
    curve, first, n_max = {}, None, 0
    for n in sorted((int(u) for u in users), reverse=True):
        length = duration_s + warmup_s
        slots = int(round((length + 0.05) / 0.5e-3))
        res, lb = _traffic_run(c, n, lambda u: video_traffic(u, length, seed=seed), frame, special, slots, seed,
                               scheduler=scheduler)
        n_ue = len(lb.ues)
        share, lat = np.ones((2, n_ue)), np.zeros((2, n_ue))
        for d, (r, limit) in enumerate(((res.dl, latency_ms[0]), (res.ul, latency_ms[1]))):
            p = r.packets
            keep = p["t"] >= warmup_s
            done = np.where(np.isfinite(p["done"]), p["done"], slots * 0.5e-3)
            delay = 1e3 * (done - p["t"])
            ok = np.isfinite(p["done"]) & (delay <= limit + 1e-9)
            for u in range(n_ue):
                k = keep & (p["ue"] == u)
                if k.any():
                    share[d, u], lat[d, u] = ok[k].mean(), np.percentile(delay[k], 99)
        curve[n] = float((share >= 0.99).all(axis=0).mean())
        if first is None:
            reach = [float(np.percentile(x, 10)) for x in share]
            first = dict(users=n, success=float(np.percentile(share.min(axis=0), 10)),
                         rate={d: r * (1.0 if x >= 0.99 else x) for d, r, x in zip(("DL", "UL"), (30.0, 10.0), reach)},
                         latency=dict(DL=float(np.percentile(lat[0], 90)), UL=float(np.percentile(lat[1], 90))))
        if curve[n] >= 0.9:
            n_max = n
            break
    how = "Packet simulation of 60 frames per second video in both directions"
    inputs = dict(configuration=c["name"], satisfied_share={str(k): v for k, v in curve.items()}, frame=frame,
                  scheduler=scheduler, bandwidth_mhz=100.0, frames_per_user=int(duration_s * 60),
                  described_load=first["users"], seed=int(seed))
    k = "composite/DU-IC/"
    return {k + "users": dict(value=float(n_max), how=how, inputs=inputs),
            k + "rate": dict(value=first["rate"], how=how, inputs=inputs),
            k + "latency": dict(value=first["latency"], how=how, inputs=inputs),
            k + "success": dict(value=first["success"], how=how, inputs=inputs)}


def energy_loaded(config: str = "A", candidate: Candidate | None = None, users: int = 2, n_slots: int = 2000,
                  seed: int = 0, monitor_ms: float = 10.0) -> dict:
    """Energy at light load (clause 7.1.6): files of 0.5 Mbytes every 200 ms
    per user, ``users`` per TRxP. The base station sleeps between
    transmissions (power model of 3GPP TR 38.864); the phone looks for data
    every ``monitor_ms`` when it has none (TR 38.840 power model). Both
    relative to full use of the resources; the reported load is the mean
    share of the resource blocks used."""
    from ..stack.drx import PDCCH, PDSCH, PowerModel as Phone
    from ..system.duplex_sim import ftp3_traffic
    from ..system.energy import CommonSignals, PowerModel, energy, load_ru
    cand = candidate or nr_reference()
    c = case("DU-IC", config, cand)
    q = configuration("DU-IC", config)["ftp3"]
    res, lb = _traffic_run(c, int(users), lambda u: ftp3_traffic(u, n_slots * 0.5e-3, 1 / q["interarrival_s"], 0.0,
                                                                q["bytes"], seed=seed), cand.frame, cand.special, n_slots, seed)
    m, sig = PowerModel(), CommonSignals()
    act = res.activity
    e = energy(act, res.kinds, m, sig, fc=c["fc"])
    full = dict(act, dl_prb=np.full_like(act["dl_prb"], act["n_prb"]), ul_prb=np.full_like(act["ul_prb"], act["n_prb"]))
    e1 = energy(full, res.kinds, m, sig, fc=c["fc"])
    network = float(e.mean_power.mean() / e1.mean_power.mean())
    phone = Phone()
    flags = np.zeros((len(lb.ues), n_slots), int)
    flags[:, ::max(1, int(round(monitor_ms / 0.5)))] = PDCCH
    tb = res.dl.tb
    flags[tb["ue"].astype(int), np.minimum(tb["slot"].astype(int), n_slots - 1)] = PDCCH | PDSCH
    p1 = float(phone.evaluate(np.full(n_slots, PDCCH | PDSCH), 0.5e-3).power)
    device = float(np.mean([phone.evaluate(f, 0.5e-3).power for f in flags]) / p1)
    lat = res.latency("DL")["packet"]
    return {"energy/DU-IC/loaded": dict(
        value=dict(network=network, device=device), how="Packet simulation, power models of 3GPP TR 38.864 and TR 38.840",
        inputs=dict(configuration=c["name"], load=float(load_ru(res)),
                    users_per_trxp=int(users), mean_file_delay_ms=1e3 * float(np.mean(lat)) if len(lat) else None,
                    slots=int(n_slots), seed=int(seed)))}


# --------------------------------------------------------------------------- #
# positioning and sensing
# --------------------------------------------------------------------------- #

def _excess_delay(scenario: str) -> tuple:
    """Mean and standard deviation of lg of the absolute time of arrival
    excess delay (s) without line of sight, M.2577-0 Table A-18."""
    from .spec import _load
    head, mu, sd = _load()["channel_tables"]["A-18"][0][:3]
    k = head.index(scenario)
    return float(mu[k]), float(sd[k])


def _first_path(h, bw):
    """Arrival time (s) of the first path from the impulse response ``h`` (n,)
    sampled at 1 / ``bw``: the first local maximum above the noise floor and
    15 dB below the peak, refined by a parabola."""
    p = np.abs(h) ** 2
    floor = np.median(p) / math.log(2)
    thr = max(p.max() * 10 ** -1.5, floor * math.log(p.size * 100))
    i = np.flatnonzero((p >= thr) & (p >= np.roll(p, 1)) & (p > np.roll(p, -1)))
    if not i.size:
        return None, 0.0
    k = int(i[0])
    a, b, d = np.sqrt(p[k - 1]), np.sqrt(p[k]), np.sqrt(p[(k + 1) % p.size])
    frac = 0.5 * (a - d) / (a - 2 * b + d) if a - 2 * b + d < 0 else 0.0
    return (k + frac) / bw, float(p[k] / floor)


def _locate(anchors, rng_m, sigma, p_los, excess, z, lo, hi):
    """Most likely horizontal position. A range is exact up to ``sigma`` (m)
    with probability ``p_los``; else it is too long by a log-normal detour
    (``excess``: mean and standard deviation of its lg in seconds, Table
    A-18). Grid search inside ``lo`` .. ``hi``, refined six times."""
    from ..geometry import SPEED_OF_LIGHT
    mu, sd = excess[0] * math.log(10) + math.log(SPEED_OF_LIGHT), excess[1] * math.log(10)

    def score(p):
        d = np.sqrt(((p[:, None, :] - anchors[None, :, :2]) ** 2).sum(2) + (anchors[:, 2] - z) ** 2)
        r = rng_m - d
        direct = np.exp(-0.5 * (r / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
        x = np.maximum(r, 1e-3)
        late = np.exp(-0.5 * ((np.log(x) - mu) / sd) ** 2) / (x * sd * math.sqrt(2 * math.pi)) * (r > 0)
        # a normal tail of 0.5 m keeps the search away from hard edges
        soft = np.exp(-0.5 * (np.minimum(r, 0) / (2 * sigma)) ** 2) * 1e-3
        return np.log(p_los * direct + (1 - p_los) * (late + soft * (r <= 0)) + 1e-9).sum(1)

    c, half = (np.asarray(lo, float) + hi) / 2, (np.asarray(hi, float) - lo) / 2
    n = 61
    for _ in range(6):
        gx, gy = np.meshgrid(c[0] + np.linspace(-half[0], half[0], n), c[1] + np.linspace(-half[1], half[1], n))
        p = np.column_stack([gx.ravel(), gy.ravel()])
        # widen the direct component to the grid step so that a narrow peak is not missed
        keep = sigma
        sigma = np.maximum(keep, half.max() / (n - 1) * 1.5)
        v = score(p)
        sigma = keep
        c = p[int(np.argmax(v))]
        half = half / 5
    return c


def positioning(environment: str = "InF-ISAC", config: str = "A", users: int = 200, seed: int = 0,
                bandwidth_hz: float | None = None, anchors: int = 12) -> dict:
    """Positioning (clause 7.1.7) with round-trip times: the arrival time of
    the first path at the nearest ``anchors`` TRxPs, from TR 38.901 channels
    with absolute time of arrival (the M.2577-0 Table A-18 delays), ideal
    muting between the stations and a reference signal over the whole band
    (default: the largest bandwidth of the configuration). Clocks do not
    matter for a round trip, and group delay errors are not modelled."""
    from .. import backend as _backend
    from ..antenna import AntennaArray
    from ..geometry import SPEED_OF_LIGHT
    from ..simulation import Receiver, Simulation, Transmitter
    from ..system.budget import resolve_scenario
    q = configuration(environment, config, "positioning")
    bw = float(bandwidth_hz or q["bandwidth_max"])
    if bw > q["bandwidth_max"]:
        raise ValueError(f"at most {q['bandwidth_max'] / 1e6:g} MHz")
    rng = np.random.default_rng([int(seed), 31])
    indoor = environment == "InF-ISAC"
    fc, h_ut = q["fc"], q["h_ue"]
    if indoor:
        gx, gy = np.meshgrid((np.arange(6) + 0.5) * q["isd"], (np.arange(3) + 0.5) * q["isd"])
        trp = np.column_stack([gx.ravel(), gy.ravel(), np.full(18, q["h_bs"])])
        lo, hi = trp[:, :2].min(0), trp[:, :2].max(0)
        xy = rng.uniform(lo, hi, (users, 2))                          # the convex hull of the base stations
        sc = resolve_scenario("InF-SH-300x150")
        power = q["power_dbm"]["20"] + 10 * math.log10(bw / 20e6)
    else:
        from ..system.network import Network
        net = Network.hexagonal(q["isd"], n_rings=2, sectors=1, h_bs=q["h_bs"], scenario="UMa", fc=fc, wrap_around=False)
        trp = np.asarray(net.positions, float)
        xy = np.zeros((0, 2))
        while len(xy) < users:                                        # around the centre site, wrap-around by symmetry
            z = rng.uniform(-q["isd"] / math.sqrt(3), q["isd"] / math.sqrt(3), (users, 2))
            a = np.abs(z)
            keep = (a[:, 1] <= q["isd"] / 2) & (a[:, 0] * math.sqrt(3) + a[:, 1] <= q["isd"]) \
                & (np.hypot(z[:, 0], z[:, 1]) >= q["min_distance"])
            xy = np.vstack([xy, z[keep]])[:users]
        lo, hi = -np.full(2, q["isd"]), np.full(2, q["isd"])
        sc, power = resolve_scenario("UMa", 19), q["power_dbm"]["100"] + 10 * math.log10(bw / 100e6)
    sim = Simulation(sc, fc=fc, seed=int(rng.integers(1 << 31)), absolute_toa=True)
    # sounding on a comb with 960 kHz steps is enough: the window is 1.04 us, longer than any detour that matters
    step = 960e3 if indoor else 240e3
    nf = int(bw // step)
    f = (np.arange(nf) - nf // 2) * step
    excess = _excess_delay("InF" if indoor else "UMa")
    noise = 10 ** ((-174 + 10 * math.log10(bw) + q["ue_nf"] - power) / 10)            # relative to the transmit power
    ue_arr, bs_arr = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5, fc=fc), AntennaArray(4, 1, "X", "3gpp", fc=fc)
    err = np.zeros(users)
    n_los = 0
    for u in range(users):
        pos = np.r_[xy[u], h_ut]
        dist = np.linalg.norm(trp - pos, axis=1)
        near = np.argsort(dist)[:anchors]
        rm, wt, at = [], [], []
        for b in near:
            if indoor:
                ori = (0.0, 90.0, 0.0)
            else:
                ori = (math.degrees(math.atan2(*(pos[:2] - trp[b, :2])[::-1])), 0.0, 0.0)   # the sector that faces the phone
                off = ((ori[0] - 30.0 + 60.0) % 120.0) - 60.0
                ori = (ori[0] - off, 0.0, 0.0)
            ch = sim.run(Transmitter(trp[b], bs_arr, orientation=ori), Receiver(position=pos, array=ue_arr), segment_length=None)
            H = _backend.frequency_response(ch.coeff[:, :, :], ch.delays, f)[0]               # (F, rx, tx)
            H = H.reshape(nf, -1) + math.sqrt(noise / 2) * (rng.standard_normal((nf, H[0].size)) + 1j * rng.standard_normal((nf, H[0].size)))
            win = np.hamming(nf)[:, None]
            h = np.fft.ifft(H * win, n=4 * nf, axis=0)             # the magnitude does not depend on the band centre
            amp = np.sqrt((np.abs(h) ** 2).sum(1))
            tau, q_snr = _first_path(amp, 4 * nf * step)
            if tau is None or q_snr < 10:
                continue
            rm.append(tau * SPEED_OF_LIGHT)
            wt.append(SPEED_OF_LIGHT / bw * max(0.1, 1.0 / math.sqrt(2 * q_snr)))         # a tenth of a sample at best
            at.append(b)
            n_los += str(ch.segments[0]["state"]).upper().startswith("LOS")
        if len(rm) < 3:
            err[u] = np.inf
            continue
        a = trp[at]
        d2 = np.maximum(np.array(rm) ** 2 - (a[:, 2] - h_ut) ** 2, 1.0) ** 0.5
        pl = np.asarray(sc.los_probability(d2, np.full(len(d2), h_ut), q["h_bs"]), float)
        p = _locate(a, np.array(rm), np.array(wt), np.clip(pl, 0.01, 0.99), excess, h_ut, lo, hi)
        err[u] = float(np.hypot(*(p - xy[u])))
    v = float(np.sort(err)[max(0, math.ceil(0.9 * users) - 1)])
    return {f"positioning/{environment}": dict(
        value=v, how="Round-trip times of the first path, most likely position with the delay statistics of Table A-18",
        inputs=dict(configuration=f"{environment}/{config}", bandwidth_mhz=bw / 1e6, users=int(users), anchors=int(anchors),
                    median_error_m=float(np.median(err)), line_of_sight_share=n_los / max(users * anchors, 1), seed=int(seed)),
        interval=interval(err, lambda e: float(np.sort(e)[math.ceil(0.9 * e.size) - 1])), samples=np.sort(err).tolist())}


def sensing_uma(config: str = "A", drops: int = 40, empty: int = 80, seed: int = 0, bandwidth_hz: float = 100e6,
                trps: str = "multiple", **kw) -> dict:
    """Sensing in the urban macro environment (clause 7.1.8): small drones
    found by the base stations themselves (monostatic, 9 sectors together),
    the simulator of 3GPP TR 38.765 with the powers and noise figures of
    M.2577-0. False alarms are type 1: something is reported in one of the
    ``empty`` drops without a target. At least 74 drops without any false
    alarm are needed to show a probability below the required 5 %."""
    from ..system.sensing import SensingConfig, SensingSimulation
    q = configuration("UMa-ISAC", config, "sensing")
    if q["fc"] > 8e9:
        raise ValueError("the bundled sensing receiver is for configurations A and B")
    cfg = SensingConfig(fc=q["fc"], power_dbm=q["power_dbm"]["100"], bandwidth=bandwidth_hz, isd=q["isd"], h_bs=q["h_bs"],
                        noise_figure_db=q["bs_nf"], trp_selection=trps, **kw)
    r = SensingSimulation(cfg, seed=seed).run(drops, empty)
    return _sensing_items("UMa-ISAC", r, "Drone sensing simulation with 9 cooperating sectors",
                          dict(configuration=f"UMa-ISAC/{config}", mode="base station monostatic", target="small drone",
                               bandwidth_mhz=cfg.bandwidth / 1e6, seed=int(seed)))


def _sensing_items(env, r, how, inputs) -> dict:
    """The requirement rows of one :class:`propagon.system.sensing.SensingResult`."""
    n, empty = sum(d.n_targets for d in r.drops), len(r.empty_drops)
    miss = sum(d.n_missed for d in r.drops)
    inputs = dict(inputs, targets=int(n), empty_drops=int(empty), false_alarm_type_2=r.false_alarm_2, velocity=r.velocity_kind)
    k = f"sensing/{env}/"
    out = {k + "detection": dict(value=1 - miss / n, how=how, inputs=inputs, interval=_wilson(n - miss, n))}
    if empty:                                                        # type 1: something is reported in an empty drop
        fa = sum(d.n_objects > 0 for d in r.empty_drops)
        out[k + "false_alarm"] = dict(value=fa / empty, how=how, inputs=inputs, interval=_wilson(fa, empty))
    else:
        out[k + "false_alarm"] = dict(value=r.false_alarm_2, how=how + " (type 2)", inputs=inputs)
    err = {"horizontal_m": r._cat("h_err"), "vertical_m": r._cat("v_err"), "velocity_ms": r._cat("vel_err")}
    if env == "InF-ISAC":
        del err["vertical_m"]                                        # required outdoors only
    for m, e in err.items():
        out[k + m] = dict(value=float(np.percentile(e, 90)) if e.size else math.inf, how=how, inputs=inputs,
                          samples=np.sort(e).tolist(), interval=interval(e, lambda z: float(np.percentile(z, 90))))
    return out


def sensing_factory(config: str = "A", drops: int = 20, empty: int = 80, seed: int = 0, bandwidth_hz: float = 100e6,
                    target: str = "agv", **kw) -> dict:
    """Sensing in the indoor factory (clause 7.1.8): moving vehicles on the
    floor (or ``target="human"``) found by the 18 ceiling stations
    themselves (:class:`~propagon.imt2030.FactorySensing`, which takes the
    other keywords). False alarms are type 1, as in :func:`sensing_uma`.
    Objects that stand still are invisible to this receiver, and the static
    background is taken to cancel completely."""
    from ..system.sensing import SensingResult
    from .factory import FactorySensing
    q = configuration("InF-ISAC", config, "sensing")
    if q["fc"] > 8e9:
        raise ValueError("the bundled sensing receiver is for configurations A and B")
    if bandwidth_hz > q["bandwidth_max"]:
        raise ValueError(f"at most {q['bandwidth_max'] / 1e6:g} MHz")
    f = FactorySensing(q, target=target, bandwidth_hz=bandwidth_hz, seed=seed, **kw)
    r = SensingResult(f.cfg, [f.drop(k) for k in range(drops)], [f.drop(100000 + k, 0) for k in range(empty)])
    return _sensing_items("InF-ISAC", r, "Sensing simulation with 18 cooperating ceiling stations",
                          dict(configuration=f"InF-ISAC/{config}", mode="base station monostatic", target=target,
                               speed_ms=list(f.speed), bandwidth_mhz=bandwidth_hz / 1e6, seed=int(seed)))
