"""Propagon: an open-source Python channel model simulator for 6G.

Powered by JuliaSpace LLC.
"""
from .antenna import AntennaArray, array_gain_db  # noqa: F401
from .geometry import SPEED_OF_LIGHT, wavelength  # noqa: F401
from .layout import Receiver, Track, Transmitter, hex_sites  # noqa: F401
from .scenarios import SCENARIOS, get_scenario  # noqa: F401
from .simulation import Channel, Simulation  # noqa: F401

__version__ = "0.3.0"
