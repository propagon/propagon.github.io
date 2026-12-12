"""Scenario parameter sets."""
from .tr38901 import (  # noqa: F401
    LSP_NAMES,
    SCENARIOS,
    InF,
    InH,
    LinkParams,
    RMa,
    SMa,
    car_loss,
    material_loss,
    Scenario,
    UMa,
    UMi,
    get_scenario,
    o2i_loss,
)
from .tr38811 import NTN, NTN_SCENARIOS  # noqa: F401,E402

SCENARIOS.update(NTN_SCENARIOS)
