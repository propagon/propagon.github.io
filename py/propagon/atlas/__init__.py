"""Propagon Atlas: the scenario library (2.10 to 2.15).

* 2.10 :mod:`propagon.atlas.format`: one open file per ray-traced scenario
  (:class:`Scenario`, :func:`load`, :func:`trace_scenario`).
* 2.11 :mod:`propagon.atlas.generator`: channels for any arrays and OFDM
  settings from stored paths (:func:`generate`).
* 2.12 :mod:`propagon.atlas.dataset`: sampling, filters, merging, Doppler,
  statistics and plots (:class:`Dataset`, :func:`merge`).
* 2.14 :mod:`propagon.atlas.library`: search the library and download
  scenarios by name (:func:`search`, :func:`download`, ``load(name)``).
* 2.15 :mod:`propagon.atlas.special`: indoor offices, factory halls, drones,
  vehicle routes, moving traffic and satellites.
* 2.13 :mod:`propagon.atlas.city`: any place on Earth to a finished scenario
  (:func:`city_scenario`, :func:`build_cities`); :func:`remake_scenario` makes a
  stored place again with real building heights and the tracer of this version.
* :mod:`propagon.atlas.sky`: satellites over real cities. The sky over a place
  is traced once (:func:`city_sky`), and :class:`Sky` flies any satellite,
  constellation or high-altitude platform through it.
* 9.1 :mod:`propagon.atlas.community`: places that Propagon users publish on
  Zenodo, checked and listed (:func:`check_upload`, :func:`community_entry`,
  ``load("community/<name>")``; commands ``propagon atlas check`` and
  ``propagon atlas submit``).
"""
from .format import (FACE_KINDS, FORMAT_VERSION, SUFFIX, DeviceSet, Scenario, fc_key, load,  # noqa: F401
                     trace_scenario, tracer_settings)
from .city import (LIBRARY_CARRIERS, LIBRARY_TRACER, TOWN_TRACER, assign_materials, bbox_around, build_cities,  # noqa: F401
                   building_centres, city_scenario, city_scene, place_base_stations, remake_scenario,
                   snap_to_buildings, user_grid)
from .generator import DEFAULTS as GENERATOR_DEFAULTS, generate, read_params  # noqa: F401,E402
from .dataset import Dataset, load_dataset, merge  # noqa: F401,E402
from .library import download, library_index, make_library_index, search  # noqa: F401,E402
from .special import (aerial_grids, add_traffic, factory_scene, free_route, indoor_scenario,  # noqa: F401,E402
                      office_scene, satellites)
from .sky import CONSTELLATIONS, Flight, Sky, city_sky, example_constellation, sky_directions, sky_satellites, skyline  # noqa: F401,E402
from .community import check_upload, community_entry, community_index  # noqa: F401,E402
