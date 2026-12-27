"""Every scenario, every modality (3.1): channels with camera, depth, LiDAR and traffic.

* :mod:`propagon.multimodal.streets`: street networks, generated or from
  OpenStreetMap (:func:`grid_streets`, :func:`streets_from_osm`).
* :mod:`propagon.multimodal.traffic`: vehicles and pedestrians on them
  (:func:`simulate_traffic`, or :class:`Traffic` step by step), SUMO files
  (:func:`read_sumo_fcd`).
* :mod:`propagon.multimodal.sensors`: :class:`CameraSensor` (RGB, depth,
  labels, boxes) and :class:`Lidar` in the scene the paths are traced in.
* :mod:`propagon.multimodal.sequence`: :func:`record` plays the traffic and
  stores all of them with the ray-traced channels, one :class:`Sequence` file.
* :mod:`propagon.multimodal.catalog`: a dataset for every scenario of every
  channel model (:func:`scenario_catalog`, :func:`make_dataset`).
"""
from .bodies import road_user, skin_permittivity  # noqa: F401
from .catalog import (CatalogEntry, catalog_entry, catalog_table, city_sequence, make_dataset, multimodal_preset,  # noqa: F401
                      scenario_catalog)
from .sensors import (LABELS, CameraSensor, Lidar, View, box_corners, colorize_labels, depth_to_points)  # noqa: F401
from .sequence import Sequence, antenna_offset, load_sequence, record  # noqa: F401
from .streets import Street, StreetNetwork, fetch_streets, find_streets, grid_streets, streets_from_osm  # noqa: F401
from .traffic import (DIMENSIONS, IDM, RoadUser, SocialForce, Traffic, Trajectories, read_sumo_fcd,  # noqa: F401
                      simulate_traffic)
