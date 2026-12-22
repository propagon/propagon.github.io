"""Ray-tracing scenes and results from and to other tools (3.2).

==========================  ==============================================
Sionna RT                   :func:`load_sionna`, :func:`save_sionna`, :func:`to_sionna`
Wireless InSite             :func:`load_insite`, :func:`load_insite_scene`, :func:`save_insite`
Aerial Omniverse DT (AODT)  :func:`load_aodt`, :func:`save_aodt`
MATLAB ray tracing          :func:`load_matlab`, :func:`save_matlab`, :func:`matlab_tools`
OpenUSD scenes              :func:`load_usd`, :func:`save_usd`
==========================  ==============================================

Every ``load_*`` function returns an :class:`propagon.atlas.Scenario`: the
scene, the devices and every path in Propagon's own format, ready for
``to_channel``, the dataset generator, Propagon Link and System, or a ``.pgs``
file. :func:`regenerate` traces the imported scene again with Propagon and
compares the two sets of paths; :func:`compare_paths` compares any two.
"""
from .aodt import load_aodt, save_aodt  # noqa: F401
from .base import InteropWarning, compare_paths, regenerate  # noqa: F401
from .insite import load_insite, load_insite_scene, save_insite  # noqa: F401
from .matlab_rays import load_matlab, matlab_tools, save_matlab  # noqa: F401
from .sionna import load_sionna, save_sionna, sionna_arrays, to_sionna  # noqa: F401
from .usd import load_usd, save_usd  # noqa: F401
