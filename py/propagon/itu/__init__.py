"""ITU-R propagation models for terrain, clutter, buildings and aircraft.

========================  ====================================================
:func:`p1812`             coverage over a terrain profile, 30 MHz to 6 GHz
:func:`p452`              interference between ground stations, 0.1 to 50 GHz
:func:`p1546`             point-to-area field strength without terrain data
:func:`p528`              aircraft links up to 20 km height
:func:`clutter_loss_terrestrial`, :func:`clutter_loss_slant`, :func:`clutter_height_gain`
                          clutter loss at one end of a path (P.2108)
:func:`building_entry_loss`  loss into a building (P.2109)
========================  ====================================================

Diffraction follows P.526 (delta-Bullington and smooth Earth)."""
from .clutter import (building_entry_loss, clutter_height_gain, clutter_loss_slant, clutter_loss_terrestrial,
                      slant_clutter_probabilities)
from .data import field_strength_tables, refractivity
from .p528 import AeronauticalLoss, p528
from .p1546 import PointToAreaLoss, p1546
from .path_profile import (CLUTTER_HEIGHTS, PathProfile, delta_bullington, effective_earth_radius, great_circle,
                           inverse_ccdf, knife_edge, spherical_earth_loss)
from .terrestrial import TerrestrialLoss, field_strength_dbuvm, p452, p1812

__all__ = ["p1812", "p452", "p1546", "p528", "PathProfile", "TerrestrialLoss", "PointToAreaLoss", "AeronauticalLoss",
           "clutter_loss_terrestrial", "clutter_loss_slant", "clutter_height_gain", "slant_clutter_probabilities",
           "building_entry_loss", "delta_bullington", "spherical_earth_loss", "knife_edge", "effective_earth_radius",
           "inverse_ccdf", "great_circle", "field_strength_dbuvm", "refractivity", "field_strength_tables",
           "CLUTTER_HEIGHTS"]
