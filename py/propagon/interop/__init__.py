"""Ray-tracing scenes and results from and to other tools (3.2),
and Propagon channels in their link simulators (3.3).

==========================  ==============================================
Sionna RT                   :func:`load_sionna`, :func:`save_sionna`, :func:`to_sionna`
Wireless InSite             :func:`load_insite`, :func:`load_insite_scene`, :func:`save_insite`
Aerial Omniverse DT (AODT)  :func:`load_aodt`, :func:`save_aodt`
MATLAB ray tracing          :func:`load_matlab`, :func:`save_matlab`, :func:`matlab_tools`
OpenUSD scenes              :func:`load_usd`, :func:`save_usd`
Sionna PHY (3.3)            :class:`CIRSource`, :func:`cir_arrays`
NeoRadium (3.3)             :func:`neoradium_channel`
MATLAB 5G Toolbox (3.3)     :func:`save_matlab_channel`, :func:`cdl_profile`, :func:`tdl_profile`, :func:`save_mat73`
==========================  ==============================================

Every ``load_*`` function returns an :class:`propagon.atlas.Scenario`: the
scene, the devices and every path in Propagon's own format, ready for
``to_channel``, the dataset generator, Propagon Link and System, or a ``.pgs``
file. :func:`load` finds out by itself which ray tracer made the files and calls
the right one (4.0). :func:`regenerate` traces the imported scene again with Propagon and
compares the two sets of paths; :func:`compare_paths` compares any two.
"""
from .aodt import load_aodt, save_aodt  # noqa: F401
from .base import InteropWarning, compare_paths, regenerate  # noqa: F401
from .detect import detect, load  # noqa: F401
from .insite import load_insite, load_insite_scene, save_insite  # noqa: F401
from .mat73 import save_mat73  # noqa: F401
from .matlab_5g import cdl_profile, save_matlab_channel, tdl_profile  # noqa: F401
from .matlab_rays import load_matlab, matlab_tools, save_matlab  # noqa: F401
from .sionna import load_sionna, save_sionna, sionna_arrays, to_sionna  # noqa: F401
from .neoradium import neoradium_channel  # noqa: F401
from .sionna_phy import CIRSource, cir_arrays  # noqa: F401
from .usd import load_usd, save_usd  # noqa: F401
