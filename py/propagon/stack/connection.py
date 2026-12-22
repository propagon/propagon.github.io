"""Connection control between a phone and the network (TS 38.331 V19.5.0
Clause 5.3): how a connection is set up, secured, configured, released,
suspended and resumed, how it moves to another cell, and how it survives a
lost radio link.

:class:`PhoneRrc` and :class:`NetworkRrc` are the two ends. They exchange
nothing but bytes: every message is encoded as on the air, and the phone
configures itself with what it decodes. Both work on a
:class:`propagon.stack.UserStack` and reach the radio through a ``link``
object with the methods of :class:`propagon.stack.control.Link`, which gives
them the time, timers, random access and the signalling bearers.

A second base station for phones that are connected has its own two ends in
:mod:`propagon.stack.scg`. Not implemented: rejection, redirection,
conditional and layer 1/2 triggered handover, small data transmission, SRB3
and full configuration.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

from .drx import DrxConfig
from .mac import UeMacConfig
from .nas import change_answer, change_command, read_service_request, read_session_message, service_request
from .pdcp import Security
from .rrc import (NrCell, RlfTimers, bearer_config, cell_group, choose, enum_number, measurement_config, read_bearers,
                  read_cell_group, read_measurements, read_message, rrc_message, rsrp_index, short_mac_i,
                  signalling_bearer)
from .security import KeyChain
from .tables import l3_tables

__all__ = ["ControlConfig", "NetworkRrc", "PhoneRrc"]


@dataclass
class ControlConfig:
    """How the network runs its connections and how fast everybody is; times
    in seconds.

    ``inactivity``: the network ends a connection after this time without
    data (``inf``: never); ``suspend``: it then keeps the context
    (RRC_INACTIVE), otherwise the phone becomes idle; ``paging_cycle``:
    paging cycle of a suspended phone (0.32 to 2.56); ``drx``: sleep cycles
    in connected mode (:class:`propagon.stack.DrxConfig`); ``mac`` and
    ``rlf``: settings of the phone's MAC and of radio link failure;
    ``offset_db``, ``hysteresis_db``, ``ttt`` and ``filter_k``: event A3,
    which triggers handovers; ``a5_dbm``: thresholds (dBm) of event A5, which
    triggers handovers to another carrier when the serving cell is worse than
    the first and the other cell better than the second; ``a4_dbm``: of event
    A4 and ``a2_dbm``: of event A2: a phone gets a second base station
    (:class:`DualConnectivity`) when one of its cells is better than the
    first, and loses it when that cell is worse than the second (None: not
    before its radio link fails); ``patience``: how long the network waits
    for a phone that its second base station does not reach any more before
    it takes that one away (``inf``: until the phone reports the failure);
    ``report_period``: phones report all cells that they hear this often
    (0.12 to 40.96, None: never); ``dedicated``: handovers get a preamble of
    their own; ``t304``: longest time for a handover; ``ciphering`` and
    ``integrity``: protection of the user data (signalling always is
    protected); ``nea``: the ciphering algorithm, 2 (AES) or 0 (none, as in
    test networks: Wireshark then reads everything without keys).

    Processing: ``phone``: share of the time that TS 38.331 and TS 38.133
    allow a phone that it really needs (1: a phone that just meets the
    standard); ``network``: time a base station needs for a message;
    ``core``: from a request to the core network until its answer; ``xn``:
    one way between two base stations; ``preparation``: from a measurement
    report to the handover command, with the request to the target cell.

    ``msg3_bytes``: size of the grant in a random access response (twice as
    much for a phone with a preamble of its own), ``msg3_transmissions``: its
    longest HARQ sequence."""
    inactivity: float = 10.0
    suspend: bool = True
    paging_cycle: float = 1.28
    drx: DrxConfig | None = None
    mac: UeMacConfig = field(default_factory=UeMacConfig)
    rlf: RlfTimers = field(default_factory=RlfTimers)
    offset_db: float = 3.0
    hysteresis_db: float = 0.0
    ttt: float = 0.16
    filter_k: int = 4
    a5_dbm: tuple = (-112.0, -108.0)
    a4_dbm: float = -108.0
    a2_dbm: float | None = -114.0
    patience: float = 0.1
    report_period: float | None = None
    dedicated: bool = True
    t304: float = 1.0
    ciphering: bool = False
    integrity: bool = False
    nea: int = 2
    phone: float = 1.0
    network: float = 0.003
    core: float = 0.010
    xn: float = 0.005
    preparation: float = 0.050
    msg3_bytes: int = 24
    msg3_transmissions: int = 4

    def __post_init__(self):
        if self.nea not in (0, 2):
            raise ValueError("the ciphering algorithm nea is 0 (none) or 2 (AES)")


class _End:
    """What both ends have in common: timers, messages in work, keys and
    bearers. ``side``: the direction in which this end transmits."""
    side = ""
    handlers: dict = {}

    def __init__(self, link, config: ControlConfig):
        self.link, self.cfg = link, config
        self.state = "idle"
        self.procedure: str | None = None
        self.timers: dict = {}
        self.keys: KeyChain | None = None
        self.secure = False
        self.nea = config.nea                                         # the phone learns it from the network
        self.context: dict | None = None                              # what a suspended connection keeps
        self.bearers: dict = {}                                       # name -> RadioBearer
        self._life, self._busy = 0, 0.0

    # -- time ------------------------------------------------------------------
    def start(self, name: str, seconds: float, action):
        """Start (again) a timer; ``action`` follows when it expires."""
        token = self.timers[name] = object()

        def expire():
            if self.timers.get(name) is token:
                del self.timers[name]
                action()

        self.link.after(seconds, expire)

    def stop(self, *names):
        """Stop timers; without names all of them."""
        for n in names or list(self.timers):
            self.timers.pop(n, None)

    def _work(self, seconds: float, action):
        """``action`` follows after ``seconds`` of processing. Messages are
        handled one after the other (Clause 5.1.2); those still in work when
        a connection ends are forgotten."""
        life, begin = self._life, max(self.link.now, self._busy)
        self._busy = begin + seconds
        self.link.after(self._busy - self.link.now, lambda: action() if life == self._life else None)

    def _drop_work(self):
        self._life += 1
        self._busy = 0.0

    def _enter(self, state: str):
        self.state = state
        self.link.entered(self.side, state)

    # -- messages ----------------------------------------------------------------
    def _send(self, name: str, value: dict | None = None, transaction: int | None = None, srb: int = 1):
        self.link.send(self.side, name, rrc_message(self.side + "-DCCH", name, value, transaction), srb)

    def receive(self, lcid: int, data: bytes, **where):
        """A message arrived on logical channel ``lcid``."""
        peer = "DL" if self.side == "UL" else "UL"
        channel = peer + ("-DCCH" if lcid else "-CCCH1" if peer == "UL" and len(data) == 8 else "-CCCH")
        name, value, transaction = read_message(channel, data)
        handler = self.handlers.get(name)
        if handler is not None:
            extra = dict(raw=data, **where) if lcid == 0 and peer == "UL" else {}
            getattr(self, handler)(value, transaction, **extra)

    # -- bearers -------------------------------------------------------------------
    def _security(self, b) -> Security | None:
        """The keys of a bearer, or None before security is active."""
        if self.keys is None or not self.secure:
            return None
        srb = b.kind == "SRB"
        use = "RRC" if srb else "UP"
        return Security(self.keys.key(use + "-enc"), self.keys.key(use + "-int"), b.identity - 1,
                        self.nea > 0 and (srb or b.ciphered), srb or b.integrity)

    def _set_up(self, bearers):
        for b in bearers:
            self.bearers[b.name] = b
            self.link.stack.configure(self.side, b, self._security(b), lambda *_: self.link.after(0.0, self.exhausted))

    def _renew(self, names):
        """Re-establish bearers with the keys in use."""
        for n in names:
            self.link.stack.renew(self.side, self.bearers[n].lcid, self._security(self.bearers[n]), self.link.now)

    def _clear(self):
        """Remove every bearer and the keys."""
        self.link.stack.release(self.side, now=self.link.now)
        self.bearers, self.keys, self.secure, self.context = {}, None, False, None

    def exhausted(self):
        """The RLC protocol gave up after its last retransmission."""


def _flagged(config: dict, flag: str) -> list:
    """Names of the bearers in a RadioBearerConfig that carry ``flag``."""
    return ([f"SRB{x['srb-Identity']}" for x in config.get("srb-ToAddModList", ()) if flag in x]
            + [f"DRB{x['drb-Identity']}" for x in config.get("drb-ToAddModList", ()) if flag in x])


def _renewal(bearers, flag: str = "reestablishPDCP") -> dict:
    """RadioBearerConfig that only sets ``flag`` for existing bearers."""
    out = {}
    for kind, key in (("SRB", "srb"), ("DRB", "drb")):
        rows = [{f"{key}-Identity": b.identity, flag: "true"} for b in bearers if b.kind == kind]
        if rows:
            out[f"{key}-ToAddModList"] = rows
    return out


# ------------------------------------------------------------------------- the phone
class PhoneRrc(_End):
    """The end in the phone. ``cell``: the :class:`NrCell` it camps on, read
    from the broadcast; ``tmsi``: its 48-bit identity (5G-S-TMSI); ``k_amf``:
    the key it shares with the core network.

    ``state`` is ``"idle"``, ``"inactive"`` or ``"connected"``; ``procedure``
    names what is going on (``"setup"``, ``"resume"``, ``"handover"``,
    ``"reestablishment"``) or is None; ``failures`` lists (time, cause)."""
    side = "UL"
    index = 0                                                         # of its serving cell in reports (servCellId)
    handlers = {"rrcSetup": "_setup", "securityModeCommand": "_security_mode", "rrcReconfiguration": "_reconfigure",
                "rrcRelease": "_release", "rrcResume": "_resume", "rrcReestablishment": "_reestablish",
                "dlInformationTransfer": "_information"}

    def __init__(self, link, config: ControlConfig, cell: NrCell, tmsi: int, k_amf: bytes, rng):
        super().__init__(link, config)
        self.cell, self.tmsi, self.k_amf, self.rng = cell, tmsi, k_amf, rng
        self.nas_count = -1                                           # number of the last NAS message
        self.nas_heard = -1                                           # and of the last one from the network
        self.c_rnti: int | None = None
        self.rlf = RlfTimers()
        self.measurements: dict | None = None                         # what to measure and report
        self.failures: list = []
        self._since: dict = {}                                        # measurement identity -> {cell: since when}
        self._reported: dict = {}                                     # measurement identity -> reported cells
        self._levels: dict = {}
        self._before = None

    def _process(self, what: str, action):
        """Work on a message. TS 38.331 Table 12.1-1 has the longest time it
        may take; the network grants the uplink for the answer after it."""
        longest = 1e-3 * l3_tables()["rrc_delay_ms"][what][-1]
        self.link.grant_after(longest)
        self._work(self.cfg.phone * longest, action)

    # -- a connection is needed -----------------------------------------------------
    def connect(self, cause: str = "mo-Data"):
        """Data wait in the phone (``"mo-Data"``) or it was paged
        (``"mt-Access"``): set up or resume the connection, unless the cell
        bars the attempt (Clause 5.3.14)."""
        if self.state == "connected" or self.procedure or (cause != "mt-Access" and "T390" in self.timers):
            return
        self.cell = self.link.best()
        if cause != "mt-Access" and self.cell.barring:
            factor, wait = self.cell.barring
            if self.rng.random() >= factor:
                self.start("T390", (0.7 + 0.6 * self.rng.random()) * wait, self.link.wake)
                return
        if self.state == "inactive":
            self._ask_to_resume(cause)
        else:
            self._ask_for_setup(cause)

    def paged(self, records) -> bool:
        """Paging (Clause 5.3.2.3): is one of the ``records`` for this
        phone? The radio network pages a suspended phone by its I-RNTI. The
        core network pages by 5G-S-TMSI, also when the network has lost the
        context of a suspended phone, which then starts again from idle."""
        identities = [r["ue-Identity"] for r in records]
        resume = self.context is not None and {"fullI-RNTI": self.context["full"]} in identities
        if not resume and {"ng-5G-S-TMSI": f"{self.tmsi:048b}"} not in identities:
            return False
        if self.state == "inactive" and not resume and self.procedure is None:
            self.link.take_back("UL")
            self._leave("idle")
        self.connect("mt-Access")
        return True

    def _ask_for_setup(self, cause: str):
        self.procedure = "setup"
        self.start("T300", self.cell.timers["t300"], lambda: self._give_up("T300"))
        self.link.access("rrcSetupRequest", rrc_message("UL-CCCH", "rrcSetupRequest", {
            "ue-Identity": {"ng-5G-S-TMSI-Part1": f"{self.tmsi:048b}"[9:]}, "establishmentCause": cause, "spare": "0"}))

    def _give_up(self, why: str):
        """T300, T301, T311 or T319 expired: no connection."""
        self.failures.append((self.link.now, why))
        self._leave("inactive" if self.state == "inactive" and why == "T300" else "idle")

    def _leave(self, state: str = "idle"):
        """Go to RRC_IDLE (Clause 5.3.11) or RRC_INACTIVE."""
        self.stop()
        self._drop_work()
        self.link.detach()
        self.link.close("UL")
        self.link.sleep(None)
        self.procedure, self.c_rnti, self.measurements = None, None, None
        self._since, self._reported = {}, {}
        if state == "idle":
            self._clear()
        self._enter(state)
        self.link.wake()

    def _information(self, v, _):
        """DLInformationTransfer (Clause 5.7.1): the core network tells which
        servers to look for again."""
        m = read_session_message(v["dedicatedNAS-Message"], self.k_amf, self.nas_heard)
        self.nas_heard = m["count"]
        self.nas_count += 1
        self._send("ulInformationTransfer", {
            "dedicatedNAS-Message": change_answer(m["session"], self.k_amf, self.nas_count)}, srb=2)
        self.link.rediscover(m["servers"])

    # -- setup ------------------------------------------------------------------------
    def _setup(self, v, transaction):
        """RRCSetup (Clause 5.3.3.4), also the answer to a request to resume
        or re-establish a connection that the network does not know."""
        if self.procedure is None:
            return
        self.stop()
        whole = self.procedure != "setup"                             # the request did not name part of the identity
        again = bool(self.bearers)
        if again:
            self.link.begins_anew()

        def done():
            if again:
                self._clear()
            self._apply(v["radioBearerConfig"], v["masterCellGroup"])
            self.procedure = None
            self._enter("connected")
            self.nas_count += 1
            tmsi = f"{self.tmsi:048b}"
            self._send("rrcSetupComplete", {
                "selectedPLMN-Identity": 1,
                "dedicatedNAS-Message": service_request(self.tmsi, k_amf=self.k_amf, count=self.nas_count),
                "ng-5G-S-TMSI-Value": {"ng-5G-S-TMSI": tmsi} if whole else {"ng-5G-S-TMSI-Part2": tmsi[:9]}},
                transaction)

        self._process("setup", done)

    def _security_mode(self, v, transaction):
        """SecurityModeCommand (Clause 5.3.4.3)."""
        def done():
            chosen = v["securityConfigSMC"]["securityAlgorithmConfig"]
            nea, nia = chosen["cipheringAlgorithm"], chosen.get("integrityProtAlgorithm")
            self.keys, self.secure, self.nea = KeyChain(self.k_amf, self.nas_count), True, int(nea[3:])
            pdcp = self.link.stack.pdcp["UL"][1]
            keys = self._security(self.bearers["SRB1"])
            if nea in ("nea0", "nea2") and nia == "nia2" and pdcp.verify(keys):
                pdcp.activate(keys, sent=1)
                self.link.rekeyed()
                self._send("securityModeComplete", {}, transaction)
            else:
                self.keys, self.secure = None, False
                self._send("securityModeFailure", {}, transaction)

        self._process("security", done)

    # -- reconfiguration ----------------------------------------------------------------
    def _apply(self, config: dict, group: dict):
        """Take over what a message says about bearers, MAC, sleep and
        timers."""
        g = read_cell_group(group)
        if g["mac"] is not None:
            self.link.stack.ue_mac.cfg = g["mac"]
            if g["mac"].data_inactivity_timer < math.inf:
                self.start("data", g["mac"].data_inactivity_timer, self._quiet)
        if g["rlf"] is not None:
            self.rlf = g["rlf"]
        if g["drx"] is not None:
            self.link.sleep(g["drx"] or None)
        self._renew([n for n in _flagged(config, "reestablishPDCP") if n in self.bearers])
        self._set_up(read_bearers(config, group, self.bearers))

    def _reconfigure(self, v, transaction):
        """RRCReconfiguration (Clause 5.3.5.3)."""
        ext = v.get("nonCriticalExtension", {})
        group = ext.get("masterCellGroup", {})
        sync = group.get("spCellConfig", {}).get("reconfigurationWithSync")

        def done():
            before = self.measurements
            if "measConfig" in v:
                self._measure_from_now(v["measConfig"])
            if sync is not None:
                return self._change_cell(v, ext, group, sync, transaction, before)
            self._apply(v.get("radioBearerConfig", {}), group)
            self.link.stack.resume("UL")
            self._send("rrcReconfigurationComplete", {}, transaction)
            self.link.open("UL")

        self._process("reconfiguration", done)

    # -- release, suspension and resumption -----------------------------------------------
    def _release(self, v, _):
        """RRCRelease (Clause 5.3.8.3): the phone waits up to 60 ms, so that
        it can confirm the message."""
        self.link.close("UL")

        def done():
            s = v.get("suspendConfig")
            if s is None or not self.secure:
                self.link.take_back("UL")
                return self._leave("idle")
            self.context = dict(full=s["fullI-RNTI"], short=s["shortI-RNTI"], ncc=s["nextHopChainingCount"],
                                cycle=enum_number(s["ran-PagingCycle"]), pci=self.cell.pci, rnti=self.c_rnti,
                                key=self.keys.key("RRC-int"), measurements=self.measurements)
            self.link.stack.suspend("UL", self.link.now)
            self._leave("inactive")

        self._work(0.060 * self.cfg.phone, done)

    def _ask_to_resume(self, cause: str):
        """RRCResumeRequest (Clause 5.3.13.3)."""
        c = self.context
        self.procedure = "resume"
        self.start("T319", self.cell.timers["t319"], lambda: self._give_up("T319"))
        message = rrc_message("UL-CCCH", "rrcResumeRequest", {
            "resumeIdentity": c["short"], "resumeCause": cause, "spare": "0",
            "resumeMAC-I": short_mac_i(c["key"], c["pci"], c["rnti"], self.cell.identity, True)})
        self.keys.move(c["ncc"], self.cell.pci, self.cell.arfcn_dl)
        self._renew(["SRB1"])
        self.link.stack.resume("UL", (1,))
        self.link.access("rrcResumeRequest", message)

    def _resume(self, v, transaction):
        """RRCResume (Clause 5.3.13.4)."""
        self.stop("T319")

        def done():
            self.measurements, self.context, self.procedure = self.context["measurements"], None, None
            self._apply(v.get("radioBearerConfig", {}), v.get("masterCellGroup", {}))
            self.link.stack.resume("UL")
            self._enter("connected")
            self._send("rrcResumeComplete", {}, transaction)
            self.link.open("UL")

        self._process("resume", done)

    # -- handover ---------------------------------------------------------------------------
    def _change_cell(self, v, ext, group, sync, transaction, measurements):
        """Reconfiguration with sync (Clause 5.3.5.5.2). ``measurements``:
        what the phone measured until now."""
        target = NrCell.read_common(sync["spCellConfigCommon"])
        self.procedure = "handover"
        self.stop("T310")
        self.start("T304", enum_number(sync["t304"]), lambda: self.fail("handoverFailure"))
        self._before = dict(pci=self.cell.pci, rnti=self.c_rnti, keys=copy.copy(self.keys), measurements=measurements)
        self._since, self._reported = {}, {}
        self.link.leaves("handover", target.pci)
        self.link.detach()
        self.c_rnti, self.cell = sync["newUE-Identity"], target
        self.keys.move(ext["masterKeyUpdate"]["nextHopChainingCount"], target.pci, target.arfcn_dl)
        self._apply(v.get("radioBearerConfig", {}), group)
        self._send("rrcReconfigurationComplete", {}, transaction)
        preamble = self._own_preamble(sync)
        t = l3_tables()["mobility_ms"]["handover"]
        self.link.after(self.cfg.phone * (1e-3 * (t["processing"] + t["margin"]) + target.ssb_period),
                        lambda: self.link.join(target, preamble) if self.procedure == "handover" else None)

    @staticmethod
    def _own_preamble(sync: dict) -> int | None:
        """The preamble that a reconfiguration with sync reserves for the
        phone."""
        cfra = sync.get("rach-ConfigDedicated", {}).get("uplink", {}).get("cfra")
        return cfra["resources"]["ssb"]["ssb-ResourceList"][0]["ra-PreambleIndex"] if cfra else None

    def arrived(self):
        """The random access in the target cell succeeded."""
        if self.procedure == "handover":
            self.stop("T304")
            self.procedure, self._before = None, None

    # -- failures ------------------------------------------------------------------------------
    def _quiet(self):
        """The data inactivity timer (Clause 5.3.8.5): a phone that hears
        nothing for this time takes its connection for lost."""
        wait = self.link.stack.ue_mac.cfg.data_inactivity_timer
        rest = self.link.last_seen + wait - self.link.now
        if rest > 1e-9:
            self.start("data", rest, self._quiet)
        else:
            self._give_up("no data")

    def exhausted(self):
        self.fail("RLC")

    def access_problem(self):
        """Random access reached its largest number of preambles (Clause
        5.3.10.3); while one of these timers runs, they decide."""
        if not {"T300", "T301", "T304", "T311", "T319"} & set(self.timers):
            self.fail("random access")

    def fail(self, cause: str):
        """The radio link or a handover failed: look for a cell and ask to go
        on there (Clauses 5.3.7.2, 5.3.7.3 and 5.3.10.3)."""
        if self.state != "connected" or self.procedure == "reestablishment":
            return
        self.failures.append((self.link.now, cause))
        self.stop()
        self._drop_work()
        if not self.secure or not any(b.kind == "DRB" for b in self.bearers.values()):
            return self._leave("idle")
        if self._before:                                              # back to the configuration of the source cell
            self.keys, old = self._before["keys"], self._before
            self.measurements = old["measurements"]
        else:
            old = dict(pci=self.cell.pci, rnti=self.c_rnti)
        self._before = None
        self._since, self._reported = {}, {}
        self.procedure = "reestablishment"
        self.link.leaves("reestablishment", None)
        self.link.detach()
        self.link.stack.pause("UL")
        self.start("T311", self.rlf.t311, lambda: self._give_up("T311"))
        self.link.search(lambda cell: self._ask_to_go_on(cell, old, cause) if "T311" in self.timers else None)

    def _ask_to_go_on(self, cell: NrCell, old: dict, cause: str):
        """RRCReestablishmentRequest (Clause 5.3.7.4)."""
        self.stop("T311")
        self.cell = cell
        self.start("T301", cell.timers["t301"], lambda: self._give_up("T301"))
        self.link.stack.renew("UL", 1, None, self.link.now)
        self.link.stack.resume("UL", (1,))
        proof = short_mac_i(self.keys.key("RRC-int"), old["pci"], old["rnti"], cell.identity)
        self.link.access("rrcReestablishmentRequest", rrc_message("UL-CCCH", "rrcReestablishmentRequest", {
            "ue-Identity": {"c-RNTI": old["rnti"], "physCellId": old["pci"], "shortMAC-I": proof},
            "reestablishmentCause": cause if cause == "handoverFailure" else "otherFailure", "spare": "0"}))

    def _reestablish(self, v, transaction):
        """RRCReestablishment (Clause 5.3.7.5)."""
        self.stop("T301")

        def done():
            self.keys.move(v["nextHopChainingCount"], self.cell.pci, self.cell.arfcn_dl)
            pdcp, keys = self.link.stack.pdcp["UL"][1], self._security(self.bearers["SRB1"])
            if not pdcp.verify(keys):
                return self._give_up("integrity")
            pdcp.activate(keys)
            self.link.rekeyed()
            self.procedure = None
            self._send("rrcReestablishmentComplete", {}, transaction)

        self._process("reestablishment", done)

    # -- measurements -----------------------------------------------------------------------------
    def monitor(self, out_of_sync: bool, in_sync: bool):
        """Radio link monitoring (Clause 5.3.10.1): indications of the
        physical layer, once per 10 ms."""
        if self.state != "connected" or self.procedure:
            self._out = self._in = 0
            return
        self._out = self._out + 1 if out_of_sync else 0
        self._in = self._in + 1 if in_sync else 0
        if "T310" in self.timers:
            if self._in >= self.rlf.n311:
                self.stop("T310")
        elif self._out >= self.rlf.n310:
            self.start("T310", self.rlf.t310, lambda: self.fail("T310"))

    _out = _in = 0

    def _measure_from_now(self, config: dict):
        """MeasConfig: take it over and start the measurement identities in
        it anew (Clause 5.5.2.3)."""
        self.measurements = read_measurements(config, self.measurements)
        for i in [x["measId"] for x in config.get("measIdToAddModList", ())] + config.get("measIdToRemoveList", []):
            self._since.pop(i, None)
            self._reported.pop(i, None)
            self.stop(f"report {i}")

    def measure(self, levels: dict):
        """Filtered RSRP (dBm) of the cells by physical identity: send the
        periodic reports, and look for the events A2 to A5 (Clauses 5.5.4.3
        to 5.5.4.6)."""
        m, own = self.measurements, self.cell
        if m is None or self.procedure or not self._active or (own is not None and own.pci not in levels):
            return
        self._levels, now = levels, self.link.now
        for i, (o, r) in sorted(m["ids"].items()):
            offsets, e = m["objects"][o]["offsets"], m["reports"][r]
            near = ({self.cell.pci: levels[self.cell.pci]} if e["event"] == "A2" else
                    {p: levels[p] + offsets.get(p, 0.0) for p in self._neighbours(i)})
            if e["event"] is None:
                if i not in self._reported:                           # the first one
                    self._reported[i] = set()
                    self._report_again(i)
                continue
            since, reported, news = self._since.setdefault(i, {}), self._reported.setdefault(i, set()), False
            for pci, x in near.items():
                begins, ends = self._met(e, x, offsets)
                if begins:
                    t = since.setdefault(pci, now)
                    if pci not in reported and now - t >= e["ttt"] - 1e-9:
                        reported.add(pci)
                        news = True
                elif ends:
                    since.pop(pci, None)
                    reported.discard(pci)
            if news:
                self._report_again(i)

    @property
    def _active(self) -> bool:
        """Is this a state in which the phone measures and reports?"""
        return self.state == "connected"

    def _met(self, e: dict, x: float, offsets: dict) -> tuple[bool, bool]:
        """The entering and the leaving condition of an event for a cell with
        the level ``x``."""
        h, a = e["hysteresis"], e.get("thresholds")
        if e["event"] == "A2":
            return x + h < a[0], x - h > a[0]
        if e["event"] == "A4":
            return x - h > a[0], x + h < a[0]
        own = self._levels[self.cell.pci]
        if e["event"] == "A3":
            level = own + offsets.get(self.cell.pci, 0.0) + e["offset"]
            return x - h > level, x + h < level
        return own + h < a[0] and x - h > a[1], own - h > a[0] or x + h < a[1]

    def _neighbours(self, i: int) -> list:
        """The cells that a measurement identity is about."""
        f = self.measurements["objects"][self.measurements["ids"][i][0]]["arfcn"]
        own = None if self.cell is None else self.cell.pci
        return [p for p in self._levels if p != own and self.link.carrier(p) == f]

    def _report_again(self, i: int):
        """Send a report, now and after every interval, as long as there is
        something to report."""
        m = self.measurements
        if m is None or i not in m["ids"] or i not in self._reported or not self._active:
            return
        e = m["reports"][m["ids"][i][1]]
        if not self.procedure:
            cells = self._neighbours(i) if e["event"] is None else [p for p in self._reported[i] if p in self._levels]
            if e["event"] is not None and not cells:
                return
            self._report(i, cells, e["cells"])
        elif e["event"] is not None:
            return
        self.start(f"report {i}", e["interval"], lambda: self._report_again(i))

    def _report(self, i: int, cells: list, most: int):
        self._send("measurementReport", self._results(i, cells, most))

    def _result(self, pci: int) -> dict:
        """MeasResultNR: how strong a cell is."""
        return {"physCellId": pci, "measResult": {"cellResults": {"resultsSSB-Cell": {
            "rsrp": rsrp_index(self._levels[pci])}}}}

    def _best(self, cells, most: int) -> list:
        """The same for the best of ``cells``, best first."""
        return [self._result(p) for p in sorted(cells, key=lambda p: -self._levels[p])[:most]]

    def _results(self, i: int, cells: list, most: int) -> dict:
        """The contents of a MeasurementReport about ``cells``."""
        near = self._best([p for p in cells if p != self.cell.pci], most)
        return {"measResults": {
            "measId": i, "measResultServingMOList": [
                {"servCellId": self.index, "measResultServingCell": self._result(self.cell.pci)}],
            **({"measResultNeighCells": {"measResultListNR": near}} if near else {})}}


# ----------------------------------------------------------------------- the network
class NetworkRrc(_End):
    """The end in the network, for one phone. ``bearers``: the data radio
    bearers it gets; ``tmsi`` and ``k_amf`` as in the core network.

    ``state`` is ``"idle"`` (no context), ``"connecting"``, ``"connected"``,
    ``"leaving"`` (release sent) or ``"inactive"``; ``cell``: where the phone
    is, as far as the network knows; ``target``: where the last handover
    leads (``procedure`` is ``"handover"`` as long as it lasts); ``handovers`` lists (time of the
    command, old cell, new cell, time of the phone's arrival or None);
    ``heard``: physical cell identity -> (number of the RSRP in the last
    report about it, time)."""
    side = "DL"
    handlers = {"rrcSetupRequest": "_setup_request", "rrcSetupComplete": "_setup_complete",
                "securityModeComplete": "_security_complete", "securityModeFailure": "_security_failure",
                "rrcReconfigurationComplete": "_reconfigured", "measurementReport": "_report",
                "rrcResumeRequest": "_resume_request", "rrcResumeComplete": "_resumed",
                "rrcReestablishmentRequest": "_reestablishment_request", "rrcReestablishmentComplete": "_reestablished",
                "ulInformationTransfer": "_information"}

    def __init__(self, link, config: ControlConfig, bearers, tmsi: int, k_amf: bytes):
        super().__init__(link, config)
        self.plan = list(bearers)
        self.tmsi, self.k_amf = tmsi, k_amf
        self.nas_count = -1
        self.cell: NrCell | None = None
        self.target: NrCell | None = None
        self.c_rnti: int | None = None
        self.handovers: list = []
        self.heard: dict = {}
        self._number = 0
        self._before: dict | None = None                              # cell, identity and keys before a move
        self._target: tuple | None = None                             # cell, identity, measConfig, key of the next one
        self._ordered: int | None = None                              # transaction of the last handover command
        self._told: dict | None = None                                # the measConfig that the phone has
        self._why: tuple | None = None                                # what the present setup is for, see _count
        self._leaving: tuple | None = None                            # cells of a handover until the path is switched
        self._nas_sent = -1                                           # number of the last NAS message to the phone
        self._news: list = []                                         # servers that the phone must look for again

    def _count(self, name: str, cell: NrCell | None = None):
        """One more event for the performance measurements, by default in
        the phone's cell."""
        self.link.count(name, cell or self.cell)

    def _transaction(self) -> int:
        self._number = (self._number + 1) % 4
        return self._number

    def _forget(self, state: str = "idle"):
        """Drop the context, or keep it for later (``"inactive"``)."""
        self.stop()
        self._drop_work()
        self.link.leave()
        self.link.detour = False
        self.procedure, self._before, self._target, self._leaving = None, None, None, None
        self.heard = {}
        if state == "idle":
            self._clear()
        self._enter(state)

    @property
    def expected_rnti(self) -> int | None:
        """The identity with which the phone will report in the target cell
        of a handover."""
        return self._target[1] if self._target else None

    # -- setup ------------------------------------------------------------------------
    def _setup_request(self, v, _, raw, cell, rnti):
        """RRCSetupRequest: answer with SRB1 (Clause 5.3.3.4). An older
        connection of the phone is void."""
        if self.state != "connecting":
            self._count("RRC.ConnEstabAtt." + v["establishmentCause"], cell)
        self._work(self.cfg.network, lambda: self._set_up_new(raw, cell, rnti, ("ConnEstab", v["establishmentCause"])))

    def _set_up_new(self, raw, cell, rnti, why: tuple):
        """``why``: (``"ConnEstab"``, ``"Resume"`` or ``"ReEstab"``, cause):
        which request leads to this new connection."""
        self._forget()
        self.cell, self.c_rnti, self._why = cell, rnti, why
        if why[0] != "ConnEstab":
            self._count("RRC.ReEstabFallbackToSetupAtt" if why[0] == "ReEstab"
                        else "RRC.ResumeFallbackToSetupAtt." + why[1])
        self.link.serve(cell)
        srb1 = signalling_bearer(1)
        self._set_up([srb1])
        self.link.answer(raw, "rrcSetup", rrc_message("DL-CCCH", "rrcSetup", {
            "radioBearerConfig": bearer_config([srb1]), "masterCellGroup": cell_group([srb1], self.cfg.mac)},
            self._transaction()))
        self._enter("connecting")
        self.start("setup", cell.timers["t300"], self._no_reply)

    def _no_reply(self):
        """The phone did not complete its setup."""
        if self._why[0] == "ConnEstab":
            self._count("RRC.ConnEstabFailCause.NoReply")
        self._lost()

    def _setup_complete(self, v, _):
        """RRCSetupComplete: the request goes on to the core network, which
        answers with the key of the connection (TS 38.300 Figure
        9.2.1.3-1)."""
        def answer():
            nas = read_service_request(v["dedicatedNAS-Message"], self.k_amf, self.nas_count)
            self.nas_count = nas["count"]
            self.keys, self.secure = KeyChain(self.k_amf, self.nas_count), True
            self.link.stack.pdcp["DL"][1].activate(self._security(self.bearers["SRB1"]), sent=1, received=1)
            self._send("securityModeCommand", {"securityConfigSMC": {"securityAlgorithmConfig": {
                "cipheringAlgorithm": f"nea{self.nea}", "integrityProtAlgorithm": "nia2"}}}, self._transaction())

        self.stop("setup")
        kind, cause = self._why
        self._count({"ConnEstab": "RRC.ConnEstabSucc.", "Resume": "RRC.ResumeSuccByFallback.",
                     "ReEstab": "RRC.ReEstabSuccWithoutUeContext"}[kind] + cause)
        self._work(self.cfg.network + self.cfg.core, answer)

    def _security_failure(self, v, _):
        self._forget()

    def _security_complete(self, v, _):
        """SecurityModeComplete: SRB2 and the data bearers follow."""
        def configure():
            new = [signalling_bearer(2)] + self.plan
            config = bearer_config(new)
            group = cell_group(new, self.cfg.mac, self.cfg.drx, rlf=self.cfg.rlf)
            self._set_up(read_bearers(config, group))                 # the values as they travel in the message
            self._send("rrcReconfiguration", {
                "radioBearerConfig": config, "nonCriticalExtension": {"masterCellGroup": group},
                **self._changed(self.cell)}, self._transaction())

        self._told = None
        self._work(self.cfg.network, configure)

    def _measurements(self, cell: NrCell, a2_dbm: float | None = None) -> dict:
        """What a phone in ``cell`` shall measure and report."""
        c = self.cfg
        return measurement_config(cell, c.offset_db, c.hysteresis_db, c.ttt, c.filter_k, self.link.others(cell),
                                  c.a5_dbm, self.link.offsets(cell), self.link.report_period(cell), a2_dbm)

    def _changed(self, cell: NrCell, tell: bool = True) -> dict:
        """A measConfig for a phone in ``cell``, unless it has the same
        already. ``tell``: it gets it now."""
        new = self._measurements(cell)
        if new == self._told:
            return {}
        if tell:
            self._told = new
        return {"measConfig": new}

    def measure_anew(self):
        """Tell the phone when it has to measure or report something else
        from now on."""
        if self.state == "connected" and not self.procedure:
            new = self._changed(self.cell)
            if new:
                self._send("rrcReconfiguration", new, self._transaction())

    def _reconfigured(self, v, transaction):
        """RRCReconfigurationComplete: of the setup, of a handover or after
        a re-establishment. While a handover is on its way, the answer to an
        earlier message can still arrive; it changes nothing."""
        if self.procedure == "handover" and transaction != self._ordered:
            return
        self.link.stack.resume("DL")
        if self.procedure == "reestablishment":
            self.procedure = None
        if self.procedure == "handover":
            when, old, new, _ = self.handovers[-1]
            self.handovers[-1] = (when, old, new, self.link.now)
            self.procedure = self._before = self._target = None
            self.link.settled()
            if self._leaving is not None and self._inside():
                self._moved("Succ")
            self.link.after(self.cfg.core, self._path_switched)
        self._ready()
        self.measure_anew()

    def _path_switched(self):
        """The core network sends its data to the new cell and has given it
        a fresh key for the next move."""
        self.link.detour = False
        self.link.routed()
        if self.keys is not None:
            self.keys.fresh = True
        if self._leaving is not None and self.procedure != "handover":
            self._moved("Succ")                                       # the source cell may forget the phone

    def _inside(self) -> bool:
        """Is the handover in progress one between cells of the same base
        station?"""
        return self._leaving[0].station == self._leaving[1].station

    def _moved(self, what: str):
        """A handover was ordered (``"Req"``) or has succeeded."""
        source, target = self._leaving
        self._count("MM.HoExe" + ("Intra" if self._inside() else "Inter") + what, source)
        self._count("MM.HoExe" + ("Intra" if source.arfcn_dl == target.arfcn_dl else "Inter") + "Freq" + what, source)
        if what == "Succ":
            self._leaving = None

    def _stranded(self, why: str):
        """A handover to another base station has failed."""
        if self._leaving is not None and not self._inside():
            self._count("MM.HoExeInterFail." + why, self._leaving[0])
        self._leaving = None

    def _ready(self):
        self.stop("lost")
        if self.state != "connected":
            self._enter("connected")
        self.link.open("DL")
        if not self.link.detour:
            self.link.routed()
        if self._news:                                                # not confirmed yet
            self._tell()
        if self.cfg.inactivity < math.inf and "inactivity" not in self.timers:
            self.start("inactivity", self.cfg.inactivity, self._quiet)

    # -- a message of the core network ----------------------------------------------------
    def inform(self, addresses):
        """Tell the phone to look for the servers with these addresses again
        (TS 23.548 Clause 6.2.3.3), now or when it is connected again."""
        self._news += [a for a in addresses if a not in self._news]
        if self.state == "connected" and self.procedure is None:
            self.start("news", 0.0, self._tell)                       # one message for all that comes at this moment

    def _tell(self):
        self._nas_sent += 1
        self._send("dlInformationTransfer", {
            "dedicatedNAS-Message": change_command(self._news, k_amf=self.k_amf, count=self._nas_sent)}, 0, srb=2)

    def _information(self, v, _):
        """ULInformationTransfer (Clause 5.7.2): the phone has got it."""
        m = read_session_message(v["dedicatedNAS-Message"], self.k_amf, self.nas_count)
        self.nas_count, self._news = m["count"], []

    # -- the end of a connection ----------------------------------------------------------
    def _quiet(self):
        """Look for the last data; release the phone when they are old."""
        rest = self.link.last_data + self.cfg.inactivity - self.link.now
        if rest > 1e-9 or self.procedure:
            self.start("inactivity", max(rest, 0.010), self._quiet)
        else:
            self.release()

    def release(self):
        """RRCRelease (Clause 5.3.8), with or without suspension."""
        value = {}
        self.link.close("DL")
        if not self.cfg.suspend:
            self._count("RRC.RelWithoutSuspendConfig")
        else:
            self.context = dict(full=f"{self.tmsi & (1 << 40) - 1:040b}", short=f"{self.tmsi & (1 << 24) - 1:024b}",
                                ncc=self.keys.offer(), pci=self.cell.pci, rnti=self.c_rnti, keys=copy.copy(self.keys))
            value["suspendConfig"] = {
                "fullI-RNTI": self.context["full"], "shortI-RNTI": self.context["short"],
                "ran-PagingCycle": choose(self.cfg.paging_cycle, "PagingCycle"),
                "nextHopChainingCount": self.context["ncc"]}
        self._enter("leaving")
        self._send("rrcRelease", value, self._transaction())
        self.start("release", 0.2, self._gone)

    def check(self):
        """While the release is on its way: has the phone confirmed it?"""
        p = self.link.stack.pdcp["DL"].get(1)
        if self.state == "leaving" and p is not None and not p.queue and not p.unacked:
            self._gone()

    def _gone(self):
        if self.context is not None:
            self.link.stack.suspend("DL", self.link.now)
            self._forget("inactive")
        else:
            self._forget()
        self.link.page()

    def exhausted(self):
        """The phone does not answer any more: wait whether it comes back."""
        if "lost" not in self.timers and self.state in ("connecting", "connected"):
            self.link.silence()
            self.start("lost", self.cfg.rlf.t311 + self.cell.timers["t301"], self._lost)

    def _lost(self):
        self._stranded("HoExeSupTimer")
        self._forget()
        self.link.page()

    # -- resumption ---------------------------------------------------------------------------
    def _resume_request(self, v, _, raw, cell, rnti):
        """RRCResumeRequest: check the phone's token, fetch the context if it
        lies in another cell, and answer on SRB1 with new keys."""
        c = self.context                                              # kept until the phone has confirmed
        known = (c is not None and v["resumeIdentity"] in (c["short"], c["full"]) and v["resumeMAC-I"] == short_mac_i(
            c["keys"].key("RRC-int"), c["pci"], c["rnti"], cell.identity, True))
        cause = v["resumeCause"]
        if self.state != "connecting":
            self._count("RRC.ResumeAtt." + cause, cell)
        if not known:
            return self._work(self.cfg.network, lambda: self._set_up_new(raw, cell, rnti, ("Resume", cause)))

        def resume():
            self.stop()
            self.keys = copy.copy(c["keys"])
            self.keys.move(c["ncc"], cell.pci, cell.arfcn_dl)
            self.cell, self.c_rnti, self._why = cell, rnti, ("Resume", cause)
            self.link.serve(cell)
            others = [b for n, b in self.bearers.items() if n != "SRB1"]
            self._renew(self.bearers)
            self.link.stack.resume("DL", (1,))
            self.link.answer(raw)
            self._enter("connecting")
            self._send("rrcResume", {"radioBearerConfig": _renewal(others),
                                     "masterCellGroup": cell_group((), self.cfg.mac, self.cfg.drx)},
                       self._transaction())
            self.start("setup", cell.timers["t319"], self._no_reply)

        away = 0.0 if cell.pci == c["pci"] else 2 * self.cfg.xn
        self._work(self.cfg.network + away, resume)

    def _resumed(self, v, _):
        """RRCResumeComplete: the data go on."""
        self.stop("setup")
        self._count("RRC.ResumeSucc." + self._why[1])
        self.context = None
        self.link.stack.resume("DL")
        self.link.after(self.cfg.core, self._path_switched)
        self._ready()
        self.measure_anew()

    # -- handover -----------------------------------------------------------------------------
    def _report(self, v, _):
        """MeasurementReport: keep what it says, and after an event look for
        the next cell of the phone."""
        r = v["measResults"]
        near = r.get("measResultNeighCells", {}).get("measResultListNR", [])
        self._hear(near + [s["measResultServingCell"] for s in r["measResultServingMOList"]])
        if r["measId"] % 2 == 0 or self.state != "connected" or self.procedure:
            return
        cells = [c for c in (self.link.cell(x["physCellId"]) for x in near)
                 if c is not None and c.pci != self.cell.pci and self.link.admits(c)]
        if cells:
            self.link.choose(cells, self.prepare)

    def _hear(self, results: list):
        """Keep the levels in a list of MeasResultNR."""
        for x in results:
            level = x["measResult"]["cellResults"].get("resultsSSB-Cell", {}).get("rsrp")
            if level is not None:
                self.heard[x["physCellId"]] = (level, self.link.now)

    def prepare(self, target: NrCell) -> bool:
        """Send the phone to another cell: ask that cell for resources first
        (``preparation``). Returns False when this is not possible now."""
        if (self.state != "connected" or self.procedure or target.pci == self.cell.pci
                or not self.link.admits(target)):
            return False
        self.procedure, self.target, self._ordered = "handover", target, None
        if self.cell.station != target.station:
            self._count("MM.HoPrepInterReq")
            self._count("MM.HoResAlloInterReq", target)
        self._work(self.cfg.preparation, lambda: self._command(target))
        return True

    def _sync(self, target: NrCell) -> tuple[int, dict]:
        """An identity in the target cell, and the reconfigurationWithSync
        that sends the phone there."""
        rnti, preamble = self.link.reserve(target, self.cfg.dedicated)
        sync = {"spCellConfigCommon": target.common(), "newUE-Identity": rnti,
                "t304": choose(self.cfg.t304, "ReconfigurationWithSync", "t304")}
        if preamble is not None:
            sync["rach-ConfigDedicated"] = {"uplink": {"cfra": {"resources": {"ssb": {
                "ssb-ResourceList": [{"ssb": 0, "ra-PreambleIndex": preamble}], "ra-ssb-OccasionMaskIndex": 0}}}}}
        return rnti, sync

    def _command(self, target: NrCell):
        """RRCReconfiguration with sync (TS 38.300 Clause 9.2.3.2). The data
        of the phone wait here and go to the target cell."""
        rnti, sync = self._sync(target)
        ncc = self.keys.offer()
        group = cell_group(sync=sync)
        group["rlc-BearerToAddModList"] = [{"logicalChannelIdentity": b.lcid, "reestablishRLC": "true"}
                                           for b in self.bearers.values()]
        new = self._changed(target, tell=False)
        self._target = (target, rnti, new.get("measConfig", self._told), ncc)
        self.handovers.append((self.link.now, self.cell.pci, target.pci, None))
        if self._leaving is not None:                                 # the last one is only just complete
            self._moved("Succ")
        self._leaving = (self.cell, target)
        if self.cell.station != target.station:
            self._count("MM.HoPrepInterSucc")
            self._count("MM.HoResAlloInterSucc", target)
        self._moved("Req")
        self.link.detour = True                                       # the source cell passes on what arrives
        self.link.stack.pause("DL", keep=(1,))
        self._ordered = self._transaction()
        self._send("rrcReconfiguration", {
            "radioBearerConfig": _renewal(self.bearers.values()), "nonCriticalExtension": {
                "masterCellGroup": group,
                "masterKeyUpdate": {"keySetChangeIndicator": False, "nextHopChainingCount": ncc}}, **new},
            self._ordered)
        self.start("lost", self.cfg.t304 + self.cfg.rlf.t311 + target.timers["t301"], self._lost)

    def arrives(self):
        """The phone reached the target cell, which serves it from now on."""
        if self._target is None:
            return
        target, rnti, self._told, ncc = self._target
        self._before = dict(pci=self.cell.pci, rnti=self.c_rnti, keys=copy.copy(self.keys))
        self._target = None
        self._drop_work()
        self.cell, self.c_rnti = target, rnti
        self.keys.move(ncc, target.pci, target.arfcn_dl)
        self.link.serve(target)
        self._renew(self.bearers)
        self.link.stack.resume("DL")

    # -- re-establishment -------------------------------------------------------------------------
    def _reestablishment_request(self, v, _, raw, cell, rnti):
        """RRCReestablishmentRequest: find the context by the old cell and
        C-RNTI, check the token, and go on with new keys; without a context
        the phone starts from the beginning (Clause 5.3.7.1)."""
        who = v["ue-Identity"]
        old = self._before or (dict(pci=self.cell.pci, rnti=self.c_rnti, keys=self.keys) if self.keys else None)
        known = (old is not None and self.state == "connected"
                 and (who["physCellId"], who["c-RNTI"]) == (old["pci"], old["rnti"]) and who["shortMAC-I"]
                 == short_mac_i(old["keys"].key("RRC-int"), old["pci"], old["rnti"], cell.identity))
        self._count("RRC.ReEstabAtt", cell)
        if self._leaving is not None:
            self._stranded("RrcReestabReq" if cell.pci == self._leaving[0].pci else "RetrUeCtxtReq")
        if not known:
            return self._work(self.cfg.network, lambda: self._set_up_new(raw, cell, rnti, ("ReEstab", "")))
        self._drop_work()

        def go_on():
            self.stop("lost")
            self.keys = copy.copy(old["keys"])
            ncc = self.keys.offer()
            self.keys.move(ncc, cell.pci, cell.arfcn_dl)
            self.cell, self.c_rnti = cell, rnti
            self.procedure, self._before, self._target = "reestablishment", old, None
            self.link.settled()
            self.link.detour = away > 0
            self.link.serve(cell)
            stack, srb1 = self.link.stack, self._security(self.bearers["SRB1"])
            stack.pause("DL", keep=(1,))
            stack.renew("DL", 1, None, self.link.now)
            stack.pdcp["DL"][1].activate(srb1, sent=1)
            self.link.answer(raw)
            self._send("rrcReestablishment", {"nextHopChainingCount": ncc}, self._transaction())
            self.start("lost", cell.timers["t301"] + self.cfg.rlf.t311, self._lost)

        away = 0.0 if cell.pci == self.cell.pci else 2 * self.cfg.xn
        self._work(self.cfg.network + away, go_on)

    def _reestablished(self, v, _):
        """RRCReestablishmentComplete: bring back SRB2 and the data
        bearers."""
        def configure():
            others = [b for n, b in self.bearers.items() if n != "SRB1"]
            self._renew(b.name for b in others)
            group = {"cellGroupId": 0, "rlc-BearerToAddModList": [
                {"logicalChannelIdentity": b.lcid, "reestablishRLC": "true"} for b in others]}
            self._send("rrcReconfiguration", {"radioBearerConfig": _renewal(others), "nonCriticalExtension": {
                "masterCellGroup": group}, **self._changed(self.cell)}, self._transaction())
            self.link.after(self.cfg.core, self._path_switched)

        self._before = None
        self._count("RRC.ReEstabSuccWithUeContext")
        self._work(self.cfg.network, configure)
