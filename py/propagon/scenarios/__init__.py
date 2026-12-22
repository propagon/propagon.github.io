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
from .tr36873 import SCENARIOS_36873, UMa3D, UMi3D  # noqa: F401,E402
from .tr37885 import SCENARIOS_37885, V2X, V2XHighway, V2XUrban  # noqa: F401,E402

SCENARIOS.update(SCENARIOS_36873)
SCENARIOS.update(SCENARIOS_37885)
from .winner2 import SCENARIOS_WINNER2  # noqa: F401,E402
from .m2135 import SCENARIOS_M2135  # noqa: F401,E402

SCENARIOS.update(SCENARIOS_WINNER2)
SCENARIOS.update(SCENARIOS_M2135)
from .d2d import SCENARIOS_D2D  # noqa: F401,E402

SCENARIOS.update(SCENARIOS_D2D)
from .mmmagic import SCENARIOS_MMMAGIC  # noqa: F401,E402

SCENARIOS.update(SCENARIOS_MMMAGIC)
from .measured_uma import SCENARIOS_MEASURED  # noqa: F401,E402

SCENARIOS.update(SCENARIOS_MEASURED)
from .m2412 import SCENARIOS_M2412  # noqa: F401,E402

SCENARIOS.update(SCENARIOS_M2412)
