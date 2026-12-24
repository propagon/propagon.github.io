"""The technology under evaluation.

A :class:`Candidate` holds what the evaluation needs to know about a radio
interface: carriers, layers, modulation, frame structure, antennas per test
configuration and the functions the inspected requirements ask for. Write
your own as a JSON or TOML file (:meth:`Candidate.load`, start from
:meth:`Candidate.save` of the bundled one).

:func:`nr_reference` is 5G NR (Release 19). No 6G radio interface is
specified yet, so NR is the reference technology of the toolkit and its
results are results of NR, not of 6G.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

__all__ = ["Candidate", "nr_reference"]


@dataclass
class Candidate:
    """``carriers``: aggregated carriers for peak rate, user rate and
    capacity, each ``dict(bandwidth_hz, scs_hz, fr)``; ``dl_layers`` /
    ``ul_layers``, ``dl_qm`` / ``ul_qm``: most layers per user and bits per
    symbol; ``frame``: TDD pattern of the system simulations and ``special``
    its S slot (downlink, guard, uplink symbols); ``latency``: arguments of
    :func:`propagon.stack.latency.user_plane_latency` and
    ``control_latency`` those of ``control_plane_latency``;
    ``antennas``: {"environment/configuration": dict(bs, txru, spacing,
    tilt, ue, ...)} replacing the defaults of
    :data:`propagon.imt2030.simulate.ANTENNAS`; ``bandwidths_mhz``: channel
    bandwidths; ``bands``: frequency bands; ``functions``: evidence for the
    inspected requirements, {"ai": [...], "resilience": [...],
    "interruption": {"ms": 0.0, "evidence": "..."}}; ``characteristics``:
    answers to the description template by item number."""

    name: str
    description: str = ""
    carriers: list = field(default_factory=list)
    dl_layers: int = 8
    ul_layers: int = 8
    dl_qm: int = 10
    ul_qm: int = 8
    frame: str = "DDDSU"
    special: tuple = (10, 2, 2)
    latency: dict = field(default_factory=dict)
    control_latency: dict = field(default_factory=dict)
    antennas: dict = field(default_factory=dict)
    bandwidths_mhz: list = field(default_factory=list)
    bands: list = field(default_factory=list)
    functions: dict = field(default_factory=dict)
    characteristics: dict = field(default_factory=dict)

    def __post_init__(self):
        self.special = tuple(self.special)
        if not self.name:
            raise ValueError("a candidate needs a name")
        for c in self.carriers:
            if not {"bandwidth_hz", "scs_hz", "fr"} <= set(c):
                raise ValueError("every carrier needs bandwidth_hz, scs_hz and fr")

    @property
    def bandwidth_hz(self) -> float:
        """Aggregated bandwidth (Hz)."""
        return float(sum(c["bandwidth_hz"] for c in self.carriers))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["special"] = list(self.special)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown candidate fields {sorted(extra)}; known: {sorted(known)}")
        return cls(**d)

    def save(self, path) -> str:
        """Write the candidate as JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return str(path)

    @classmethod
    def load(cls, path) -> "Candidate":
        """Read a candidate from a ``.json`` or ``.toml`` file."""
        p = Path(path)
        if p.suffix.lower() == ".toml":
            try:
                import tomllib
            except ImportError:                                      # Python 3.10
                import tomli as tomllib
            return cls.from_dict(tomllib.loads(p.read_text(encoding="utf-8")))
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def nr_reference() -> Candidate:
    """5G NR as the reference technology: six aggregated 100 MHz carriers at
    30 kHz (NR aggregates up to 16), 8 downlink layers with 1024QAM and 8
    uplink layers with 256QAM, 4-symbol mini-slots for the latency."""
    return Candidate(
        name="5G NR (3GPP Release 19), reference",
        description="3GPP NR, the technology of IMT-2020, evaluated with the IMT-2030 methods as a reference. "
                    "It is not a 6G proposal.",
        carriers=[dict(bandwidth_hz=100e6, scs_hz=30e3, fr="FR1") for _ in range(6)],
        latency=dict(pattern="FDD", scs_khz=30, capability=2, mapping="B", symbols=4, p=0.1),
        control_latency=dict(pattern="DDDSU", scs_khz=30, capability=2, mapping="B", symbols=7),
        bandwidths_mhz=[5, 10, 20, 40, 50, 100, 200, 400, 800, 1600, 2000],
        bands=["FR1 (410 to 7125 MHz)", "FR2-1 (24.25 to 52.6 GHz)", "FR2-2 (52.6 to 71 GHz)"],
        functions=dict(
            ai=["Data collection and model inference for beam management, positioning and CSI (3GPP TR 38.843)"],
            resilience=["Integrated access and backhaul nodes (relays), 3GPP TS 38.174",
                        "Network-controlled repeaters, 3GPP TS 38.106", "Sidelink relays through other phones"],
            interruption=dict(ms=0.0, evidence="Beam mobility inside a cell and dual active protocol stack handover: "
                                               "the phone keeps sending and receiving (3GPP TR 37.910)")))
