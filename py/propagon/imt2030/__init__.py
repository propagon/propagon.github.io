"""IMT-2030 (6G) technology evaluation following Reports ITU-R M.2576, M.2577
and M.2578.

The three reports were published in December 2026. This package holds their
requirements, test environments and templates as data
(:mod:`~propagon.imt2030.spec`), runs the evaluation methods for a radio
technology you describe (:class:`Candidate`), judges the results and writes a
report that others can repeat (:class:`Evaluation`, :func:`report`,
:func:`fill_template`).

No 6G radio interface is specified yet. The bundled technology is 5G NR
(:func:`nr_reference`), as a reference."""

from .analytic import (area_traffic_capacity, energy_unloaded, inspection, interruption, latency, peak,
                       user_data_rate)
from .candidate import Candidate, nr_reference
from .channel import compare_channel_tables
from .evaluation import PLANS, Evaluation, plan
from .factory import FactorySensing
from .linkbudget import format_link_budget, link_budget_table, shadow_margin
from .report import fill_template, report
from .simulate import (composite, connection_density, energy_loaded, mobility, positioning, reliability, sensing_factory,
                       sensing_uma, spectral_efficiency, uplink_sinr, uplink_user_rate)
from .spec import acceptance, configuration, documents, environments, meets, requirements
from .uplink import UplinkMIMO, UplinkResult

__all__ = [
    "documents", "requirements", "environments", "configuration", "meets", "acceptance",
    "Candidate", "nr_reference", "Evaluation", "plan", "PLANS", "report", "fill_template",
    "peak", "latency", "interruption", "inspection", "user_data_rate", "area_traffic_capacity", "energy_unloaded",
    "spectral_efficiency", "uplink_user_rate", "uplink_sinr", "mobility", "reliability", "connection_density",
    "composite", "energy_loaded", "positioning", "sensing_uma", "sensing_factory",
    "FactorySensing", "link_budget_table", "format_link_budget", "shadow_margin", "compare_channel_tables",
    "UplinkMIMO", "UplinkResult",
]
