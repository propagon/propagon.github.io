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
"""
from .budget import LinkBudget, link_budget, sinr_map, thermal_noise_dbm  # noqa: F401
from .network import Cell, DropRule, Network, UEs  # noqa: F401
from .calibration import calibrate_full, calibrate_layout, config1_bs_array, reference_cdf  # noqa: F401
from .fading import NetworkChannel, PortPattern  # noqa: F401
from . import traffic  # noqa: F401
from .traffic import (FTPModel1, FTPModel2, FTPModel3, FullBuffer, Packets, PeriodicTraffic,  # noqa: F401
                      XRTraffic, mixed_arrivals)

__version__ = "0.2.0"
