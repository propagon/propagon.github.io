"""The Moon and Mars: worlds, height maps, soils, air and dust (8.0).

::

    from propagon import planets as pp

    site = pp.fetch_heights("moon", -89.45, -137.3, 8000, spacing=5)      # 8 km around a place at the south pole
    x, z = pp.fetch_profile("moon", (-89.45, -137.3), azimuth=90, length=10e3)       # heights along a line
    soil = pp.lunar_soil(iron_titanium=8)                                 # layered ground for that place
    w = fw.TerrainWave(x, z, 2.4e9, height=10, ground=soil, radius=pp.MOON.radius)

    pp.MOON.horizon(10) + pp.MOON.horizon(1.5)                            # how far two antennas see each other

Height maps come from NASA's missions; the 59 m map of the Moon also uses JAXA's
Kaguya and the 200 m map of Mars ESA's Mars Express. Propagon reads them from the
U.S. Geological Survey's open archive on Amazon S3 and only downloads the part
around the place. :data:`HEIGHT_MAPS` lists them with their credits.

There is no air on the Moon, and so little on Mars that waves travel straight
and nearly without loss: hills, craters, the short distance to the horizon and
the dry ground decide how far a radio reaches.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

from .terrain import MapProjection, Terrain, coarser_copy, geotiff_info, goes_around, sample_map

_C = 299792458.0
__all__ = ["World", "EARTH", "MOON", "MARS", "HeightMap", "HEIGHT_MAPS", "fetch_heights", "fetch_profile", "skyline", "travel", "lunar_soil", "martian_soil", "rock",
           "regolith", "rock_roughness", "SHIELDED_ZONE", "beyond_edge", "shielding_db", "quiet_from", "mars_field", "mars_air", "mars_pressure", "mars_dust", "dust_cloud", "mars_zenith_loss_db", "mars_clouds", "lunar_temperature", "ground_temperature",
           "moon_brightness", "DISCS", "disc_temperature", "sky_temperature", "antenna_temperature"]


@dataclasses.dataclass(frozen=True)
class World:
    """A planet or moon. Lengths in m, ``gm`` in m^3/s^2, ``rotation`` in rad/s
    against the stars. ``refractivity``: of the air at the ground in N-units, and
    ``scale_height`` in m over which it falls to 1/e."""

    name: str
    radius: float
    equatorial_radius: float
    gm: float
    j2: float
    rotation: float
    refractivity: float = 0.0
    scale_height: float = 1.0

    @property
    def effective_radius(self) -> float:
        """Radius on which rays are straight lines: the air bends them slightly."""
        return self.radius / (1 - self.radius * self.refractivity * 1e-6 / self.scale_height)

    def horizon(self, height):
        """Distance in m to the horizon of a smooth world, from ``height`` m."""
        h, a = np.asarray(height, float), self.effective_radius
        return np.sqrt(h * (2 * a + h))

    @property
    def day(self) -> float:
        """Length of a turn against the stars, in seconds."""
        return 2 * math.pi / self.rotation


# Moon: GM of the DE440 ephemeris and J2 as quoted in arXiv:2406.16147, radius of the LOLA maps, turn of 27.321661 days.
# Mars: arXiv:2507.21388 (GM, rotation), J2 of Konopliv et al. (2011), radii of NASA's Mars fact sheet; the air is
# 95 % carbon dioxide at 6.1 hPa and 210 K, which gives 3.9 N-units (133.5 K/hPa for carbon dioxide).
EARTH = World("Earth", 6371000.0, 6378137.0, 3.986004418e14, 1.08262668e-3, 7.2921150e-5, 315.0, 7350.0)
MOON = World("Moon", 1737400.0, 1737400.0, 4.902800118e12, 2.033e-4, 2 * math.pi / (27.321661 * 86400))
MARS = World("Mars", 3389500.0, 3396190.0, 4.282837e13, 1.9566e-3, 7.088218e-5, 3.9, 11100.0)
_WORLDS = {"earth": EARTH, "moon": MOON, "mars": MARS}


def _world(world) -> World:
    if isinstance(world, World):
        return world
    try:
        return _WORLDS[str(world).lower()]
    except KeyError:
        raise ValueError(f"unknown world {world!r}; one of {', '.join(_WORLDS)}") from None


def travel(world, start, azimuth, distance):
    """Latitude and longitude after ``distance`` m from ``start (lat, lon)`` along the
    great circle that leaves at ``azimuth`` degrees clockwise from north."""
    la, lo = np.radians(np.asarray(start, float))
    az, d = np.broadcast_arrays(np.radians(np.asarray(azimuth, float)), np.asarray(distance, float) / _world(world).radius)
    lat = np.arcsin(np.clip(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(az), -1, 1))
    lon = lo + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(lat))
    return np.degrees(lat), (np.degrees(lon) + 180) % 360 - 180


@dataclasses.dataclass(frozen=True)
class HeightMap:
    """A public height map: ``spacing`` in m, address of the GeoTIFF, credit line.
    ``copies``: the file also holds coarser copies, so that large areas are read quickly.
    ``spikes``: the file holds single wrong points; those more than this many metres off the ground around them are left out (see :func:`~propagon.terrain.sample_map`)."""

    world: str
    spacing: float
    url: str
    covers: str
    credit: str
    copies: bool = False
    spikes: float | None = None


_S3 = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
_LOLA, _MOLA = "NASA/GSFC/MIT, Lunar Orbiter Laser Altimeter", "NASA/GSFC, Mars Orbiter Laser Altimeter"
HEIGHT_MAPS = {
    "moon-118m": HeightMap("moon", 118.45, _S3 + "Lunar_LRO_LOLA_Global_LDEM_118m_Mar2014.tif", "the whole Moon", _LOLA,
                           spikes=118.0),                                      # some points near the poles are up to 8 km too high or low
    "moon-59m": HeightMap("moon", 59.225, _S3 + "LolaKaguya_Topo/Lunar_LRO_LOLAKaguya_DEMmerge_60N60S_512ppd.tif",
                          "60 degrees south to 60 degrees north", _LOLA + " and JAXA, SELENE Terrain Camera", spikes=59.0),
    "moon-south-5m": HeightMap("moon", 5.0, _S3 + "Lunar_safed/LMAP/SouthPolar/ldem_87s_5mpp_cog.tif", "south of 87 degrees south", _LOLA, True),
    "haworth-1m": HeightMap("moon", 1.0, _S3 + "Lunar_Photoclinometry/Haworth-SfS/Lunar_LROnac_Haworth_sfs-dem_1m_v3.tif",
                            "Haworth crater", "NASA/GSFC/Arizona State University, Lunar Reconnaissance Orbiter Camera; USGS"),
    "apollo17-1.5m": HeightMap("moon", 1.5, _S3 + "Apollo17/APOLLO17_DTM_150CM.TIFF", "the Taurus-Littrow valley of Apollo 17",
                               "NASA/GSFC/Arizona State University, Lunar Reconnaissance Orbiter Camera; USGS"),
    "mars-463m": HeightMap("mars", 463.09, _S3 + "Mars_MGS_MOLA_DEM_mosaic_global_463m.tif", "the whole of Mars", _MOLA),
    "mars-200m": HeightMap("mars", 200.0, _S3 + "Mars/HRSC_MOLA_Blend/Mars_HRSC_MOLA_BlendDEM_Global_200mp_v2.tif", "the whole of Mars",
                           "ESA/DLR/FU Berlin, Mars Express HRSC; NASA/GSFC, Mars Orbiter Laser Altimeter; USGS"),
    "jezero-1m": HeightMap("mars", 1.0, _S3 + "mars2020_trn/HiRISE/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif",
                           "Perseverance's landing site in Jezero crater", "NASA/JPL-Caltech/University of Arizona, HiRISE; USGS"),
    # Not 1 m everywhere: gaps between the images are filled with flat blocks of 20 m from coarser maps, and the ground jumps by up to 12 m at their edges.
    "gale-1m": HeightMap("mars", 1.0, _S3 + "MSL_Gale_DEM_Mosaic_1m_v3.tif", "Curiosity's part of Gale crater, with blocks of 20 m where the 1 m images have gaps",
                         "NASA/JPL-Caltech/University of Arizona, HiRISE; USGS"),
}
_INFO: dict = {}


def _info(name):
    if name not in _INFO:
        _INFO[name] = geotiff_info(HEIGHT_MAPS[name].url)
    return _INFO[name]


def _by_fit(world, spacing):
    """The maps of a world, the best for this spacing first: fine enough and quick to read, then the coarsest that is fine enough, then the finest of the rest."""
    names = sorted((n for n, m in HEIGHT_MAPS.items() if m.world == world.name.lower()), key=lambda n: -HEIGHT_MAPS[n].spacing)
    if not names:
        raise ValueError(f"no height maps of {world.name} here; for the Earth use propagon.terrain.fetch_dem")
    fine = [n for n in names if spacing is not None and HEIGHT_MAPS[n].spacing <= spacing * 1.001]
    return sorted(fine, key=lambda n: not HEIGHT_MAPS[n].copies) + [n for n in names[::-1] if n not in fine]


def _choose(world, lat, lon, spacing, source):
    """The map to use: the best of :func:`_by_fit` that covers all places."""
    if source is not None:
        if source not in HEIGHT_MAPS and not str(source).lower().endswith((".tif", ".tiff")):
            raise ValueError(f"unknown height map {source!r}; one of {', '.join(HEIGHT_MAPS)} or the path of a GeoTIFF")
        return source
    for name in _by_fit(world, spacing):
        if _covered(_info(name), lat, lon).all():
            return name
    raise ValueError("no height map covers this place")


def _spacing(info) -> float:
    return info["dx"] * info["metres"]


def _covered(info, lat, lon):
    """Which places lie on a map, a few of its pixels from the edge."""
    x, y = MapProjection(info).to_map(np.asarray(lat, float), np.asarray(lon, float))
    c, r = (x - info["x0"]) / info["dx"], (info["y0"] - y) / info["dy"]
    around, poles = goes_around(info)                                      # such a map has no edge in the east or west
    return (around | (c > 3) & (c < info["width"] - 3)) & (poles | (r > 3) & (r < info["height"] - 3))


def _heights(source, lat, lon, cache_dir, spacing=None, inside=False):
    """Heights from a map; ``inside``: NaN for places outside of it."""
    from .scene import _default_cache

    known = source in HEIGHT_MAPS
    src, info = (HEIGHT_MAPS[source].url, _info(source)) if known else (source, geotiff_info(source))
    info, cache_dir = coarser_copy(src, info, spacing), cache_dir or (_default_cache("planets") if known else None)
    spikes = HEIGHT_MAPS[source].spikes if known else None
    if not inside:
        return sample_map(src, lat, lon, info, cache_dir, spikes=spikes)
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    out, on = np.full(lat.shape, np.nan), _covered(info, lat, lon)
    if on.any():
        out[on] = sample_map(src, lat[on], lon[on], info, cache_dir, spikes=spikes)
    return out


def fetch_profile(world, start, end=None, azimuth: float | None = None, length: float | None = None, spacing: float | None = None,
                  source: str | None = None, cache_dir=None):
    """Heights along a great circle, from ``start (lat, lon)`` to ``end``, or over
    ``length`` m at ``azimuth`` degrees from north.

    Returns ``x`` (distance in m) and ``z`` (height in m above the sphere of the
    map), ready for :class:`~propagon.fullwave.TerrainWave` with ``radius=world.radius``.
    ``spacing``: distance of the points (default: that of the finest map there).
    ``source``: a name of :data:`HEIGHT_MAPS` or the path of a GeoTIFF."""
    w = _world(world)
    if end is not None:
        (a, b), (c, d) = np.radians(np.asarray(start, float)), np.radians(np.asarray(end, float))
        azimuth = math.degrees(math.atan2(math.sin(d - b) * math.cos(c), math.cos(a) * math.sin(c) - math.sin(a) * math.cos(c) * math.cos(d - b)))
        h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
        length = 2 * w.radius * math.asin(min(1.0, math.sqrt(h)))
    if azimuth is None or not length:
        raise ValueError("give the end of the line, or its azimuth and length")
    source = _choose(w, *travel(w, start, azimuth, np.linspace(0, length, 200)), spacing, source)
    step = spacing or (HEIGHT_MAPS[source].spacing if source in HEIGHT_MAPS else _spacing(geotiff_info(source)))
    x = np.linspace(0, length, max(int(round(length / step)), 2) + 1)
    return x, _heights(source, *travel(w, start, azimuth, x), cache_dir, spacing)


def fetch_heights(world, lat: float, lon: float, size, spacing: float | None = None, source: str | None = None, cache_dir=None,
                  material=None, flat: bool = True) -> Terrain:
    """Terrain of ``size`` m (one number, or width and height) around a place.

    ``x`` points east and ``y`` north at the place, in m; ``z`` is relative to the
    ground there. ``flat=True`` gives ``z`` in the flat frame of a scene, where the
    ground falls away with the curve of the planet, so that straight rays are right.
    ``flat=False`` gives heights above the level surface and sets ``terrain.radius``.
    ``material``: name of the ground (default: :func:`regolith` of that world)."""
    w = _world(world)
    material = material or regolith(w).name
    wide, high = (size, size) if np.ndim(size) == 0 else size
    X, Y = np.meshgrid(np.array([-1, 1]) * wide / 2, np.array([-1, 1]) * high / 2)
    azimuth, reach = np.degrees(np.arctan2(X, Y)), np.hypot(X, Y)
    source = _choose(w, *travel(w, (lat, lon), azimuth, reach), spacing, source)
    step = spacing or (HEIGHT_MAPS[source].spacing if source in HEIGHT_MAPS else _spacing(geotiff_info(source)))
    x, y = (np.arange(-int(q / 2 / step), int(q / 2 / step) + 1) * step for q in (wide, high))
    X, Y = np.meshgrid(x, y)
    d = np.hypot(X, Y)
    ground = 2 * w.radius * np.arcsin(np.minimum(d / (2 * w.radius), 1)) if not flat else w.radius * np.arcsin(np.minimum(d / w.radius, 1))
    z = _heights(source, *travel(w, (lat, lon), np.degrees(np.arctan2(X, Y)), ground), cache_dir, spacing)
    z0 = float(z[len(y) // 2, len(x) // 2])
    if flat:
        z = (w.radius + z) * np.cos(ground / w.radius) - (w.radius + z0)
    else:
        z = z - z0
    credit = HEIGHT_MAPS[source].credit if source in HEIGHT_MAPS else str(source)
    return Terrain(x, y, z, origin=(lat, lon), material=material, elevation_at_origin=z0, source=credit,
                   radius=None if flat else w.effective_radius + z0, curve=w.radius + z0 if flat else None)


def skyline(world, lat: float, lon: float, height: float = 2.0, azimuths=72, reach: float | None = None, source: str | None = None, cache_dir=None):
    """Elevation angle of the highest ground in every direction, in degrees above
    the level plane, seen from ``height`` m above the ground. Satellites, the Earth
    and the sun are hidden below it.

    ``azimuths``: a number of directions all around, or a list in degrees from
    north. ``reach``: how far to look in m, by default as far as a mountain of 6 km
    sticks out over a smooth horizon. Close ground is read from the finest map and
    far ground, or what lies outside of that map, from coarser ones. Returns the
    azimuths and the angles."""
    w = _world(world)
    az = np.arange(azimuths) * 360.0 / azimuths if np.ndim(azimuths) == 0 else np.asarray(azimuths, float)
    R, here = w.effective_radius, (lat, lon)
    near = _choose(w, *travel(w, here, az, 100.0), None, source)
    known = near in HEIGHT_MAPS
    b, reach = (HEIGHT_MAPS[near].spacing if known else _spacing(geotiff_info(near))), reach or math.sqrt(2 * R * 6000.0)
    eye = R + float(_heights(near, *travel(w, here, 0.0, 0.0), cache_dir)) + height
    top, start, step = np.full(len(az), -90.0), b, b
    while start < reach:
        stop = min(400 * step, reach)
        r = np.arange(start, stop + step / 2, step)
        la, lo = travel(w, here, az[:, None], r)
        z = np.full(la.shape, np.nan)
        if not known or HEIGHT_MAPS[near].copies or step <= 16 * b:
            z = _heights(near, la, lo, cache_dir, step, inside=True)
        for name in _by_fit(w, max(step, 100.0)) if known else ():
            out = np.isnan(z)
            if name != near and out.any():
                z[out] = _heights(name, la[out], lo[out], cache_dir, step, inside=True)
        up = np.degrees(np.arctan2((R + z) * np.cos(r / R) - eye, (R + z) * np.sin(r / R)))
        top = np.fmax(top, np.where(np.isnan(up), -90.0, up).max(1))
        start, step = stop, 4 * step
    return az, top


# ---- the ground ------------------------------------------------------------------------
_SOLID = 1.919                                                             # permittivity of lunar material of 1 g/cm3 (Carrier et al. 1991)


def _basalt(density, iron_titanium):
    """Permittivity of dry basaltic soil or rock: ``density`` in g/cm3, share of
    FeO + TiO2 in weight percent (Carrier, Olhoeft and Mendell, Lunar Sourcebook, 1991, section 9.1)."""
    density = np.asarray(density, float)
    e = _SOLID ** density
    return e - 1j * e * 10 ** (0.038 * iron_titanium + 0.312 * density - 3.260)


def _soil(fc, density, model, iron_titanium, titanium):
    """Permittivity of the Moon's loose ground of one density at one frequency."""
    if model == "itu":
        from .itu.p2170 import regolith_permittivity
        return complex(regolith_permittivity(fc, density, iron_titanium))
    f, e = fc / 1e9, _SOLID ** density
    power = f ** 0.069 - 3.79 if titanium is None else (f ** -0.0025 - 0.958) * titanium - 2.65
    return complex(e, -e * 10 ** (0.312 * density + power))


def lunar_soil(iron_titanium: float = 8.0, rock: float | None = None, name: str | None = None, model: str = "samples", titanium: float | None = None):
    """The ground of the Moon: dust on top, packed harder with every centimetre.

    The density rises from 1.1 to 1.8 g/cm3 with a scale of 7 cm (Hayne et al.,
    JGR Planets 122, 2017), and permittivity and loss follow density and the share
    ``iron_titanium`` of FeO + TiO2 in weight percent: about 5 to 8 in the bright
    highlands and at the poles, 15 to 26 in the dark plains. ``rock``: depth in m
    of solid basalt below. Returns a :class:`~propagon.fullwave.LayeredGround`.

    ``model``: where the loss comes from.

    * ``"samples"``: soil of the Apollo missions, measured at 450 MHz and taken as the same at every frequency. Its loss tangent of 0.004 in the
      highlands is what the radar of Chang'E-4 found on the far side at 500 MHz (0.003 to 0.004; arXiv:2203.02840).
    * ``"radiometer"``: fits to the microwave radiometer of Chang'E-2 at 3, 7.8, 19.35 and 37 GHz (Siegler et al., JGR Planets 125, 2020, as quoted
      in arXiv:2203.02840), for the highlands or, with ``titanium`` in percent of TiO2, for the plains. Take it above 2 GHz where the
      depth of the wave in the ground counts: it loses 2 to 3 times more than the samples.
    * ``"itu"``: density and loss of ITU-R P.2170-0, Part C (:mod:`propagon.itu.p2170`), far too lossy above about 8 GHz."""
    from .fullwave.ground import LayeredGround
    if model not in ("samples", "radiometer", "itu"):
        raise ValueError(f"unknown model {model!r}; one of samples, radiometer, itu")
    if model == "itu":
        from .itu.p2170 import regolith_density as density
    else:
        def density(z):
            return 1.80 - 0.70 * np.exp(-np.asarray(z) / 0.07)

    def eps(z):
        if model == "samples":
            return _basalt(density(z), iron_titanium)
        return [functools.partial(_soil, density=float(d), model=model, iron_titanium=iron_titanium, titanium=titanium) for d in density(z)]
    solid = [] if rock is None else [(float(rock), _solid_moon() if model == "itu" else complex(_basalt(3.0, iron_titanium)))]
    return LayeredGround.from_profile(eps, 0.4 if model != "itu" else 1.0, 16, name or "lunar soil", below=solid)


def martian_soil(permittivity: float = 3.6, loss_tangent: float = 0.0087, rock: float | None = None, name: str | None = None):
    """The ground of Mars: sand and dust with ``permittivity`` 3.6 and a loss
    tangent of 0.0060 to 0.0114, as the radar of the rover Zhurong measured in the
    upper 5 m of Utopia Planitia (Geophys. Res. Lett. 50, July 2023). The radar of
    Perseverance found 0.014 (Q = 70) in the floor of Jezero crater. ``rock``:
    depth in m of solid basalt below. Returns a :class:`~propagon.fullwave.LayeredGround`."""
    from .fullwave.ground import LayeredGround
    soil = complex(permittivity, -permittivity * loss_tangent)
    return LayeredGround([(soil, None)] if rock is None else [(soil, float(rock)), (complex(_basalt(3.0, 19.0)), None)], name or "Martian soil")


def _moon_rock(fc, **rock):
    from .itu.p2170 import rock_permittivity
    return complex(rock_permittivity(fc, **rock))


def _solid_moon(density=3.0, temperature=250.0):
    return functools.partial(_moon_rock, density=density, temperature=temperature, iron_titanium=11.0)


def rock(world="moon", density: float = 3.0, loss_tangent: float | None = None, temperature: float = 250.0, name: str | None = None):
    """Solid rock of a world without loose ground on it, such as the walls of a lava tube, a cliff or a tunnel.

    The permittivity is 1.919 to the power of ``density`` in g/cm3, as for all dry lunar rocks and basalts: 7.1 at 3.0. The loss tangent:

    * Moon: ITU-R P.2170-0, eq. (C-10), with 11 % of iron and titanium oxides, 0.005 at 450 MHz and 0.006 at 2.4 GHz. ``temperature`` in K counts
      only below about 1 kHz. The older formula for the samples of Apollo gives 0.01 for 8 % and 0.05 for 26 % of these oxides.
    * Mars: 0.0142, from the damping that the radar of Perseverance measured in the volcanic floor of Jezero crater between 150 and 1200 MHz
      (Q = 70.4 +- 7.7, or 2.6 dB/m at 675 MHz; Eide et al., Geophys. Res. Lett. 50, 2023). Salty or wet rock would lose far more.

    Returns a :class:`~propagon.fullwave.LayeredGround`: ``.permittivity(fc)`` gives the numbers and ``.material()`` the material of a scene."""
    from .fullwave.ground import LayeredGround
    w = _world(world)
    if w is EARTH:
        raise ValueError("rock of the Moon or Mars; for the Earth use propagon.materials")
    if loss_tangent is None and w is MOON:
        solid = _solid_moon(density, temperature)
    else:
        solid = _SOLID ** density * complex(1, -(1 / 70.4 if loss_tangent is None else loss_tangent))
    return LayeredGround([(solid, None)], name or f"rock of {'the Moon' if w is MOON else w.name}")


def rock_roughness(share: float) -> float:
    """Standard deviation in m of the height of loose rocks, for ``roughness`` of :class:`~propagon.fullwave.TerrainWave`.

    ``share``: part of the ground that rocks cover: 0.19 where Pathfinder landed on Mars, less than 0.01 in most places of the Moon.
    Their sizes follow the curves of Golombek and Rapp (J. Geophys. Res. 102, 1997), made for the landing sites on Mars: rocks wider than
    ``D`` metres cover ``share * exp(-(1.79 + 0.152 / share) * D)``. Each is taken as half a ball on the ground. For the Moon the
    sizes are only a guess."""
    if not 0 <= share < 1:
        raise ValueError("share is a part of the ground, from 0 to 1")
    return math.sqrt(share * (0.25 - share / 9)) / (1.79 + 0.152 / share) if share else 0.0


def regolith(world):
    """The usual ground of a world as a material: ``"lunar-regolith"`` or ``"martian-regolith"``."""
    from .materials import MATERIALS
    key = {"moon": "lunar-regolith", "mars": "martian-regolith"}[_world(world).name.lower()]
    if key not in MATERIALS:
        {"lunar-regolith": lunar_soil, "martian-regolith": martian_soil}[key]().material(key)
    return MATERIALS[key]


# ---- behind the edge of a world --------------------------------------------------------
#: Degrees behind the mean edge of the Moon, as seen from the Earth, where its shielded zone begins (Recommendation ITU-R RA.479-5): no transmitter closer than
#: 100,000 km to the Earth ever looks there, however the Moon wobbles. The zone is kept free for radio astronomy, see ``shielded`` in
#: :func:`propagon.deepspace.allowed`.
SHIELDED_ZONE = 23.2


def beyond_edge(lat, lon):
    """Degrees by which a place on the Moon lies behind its mean edge as seen from the Earth, negative on the near side. The edge itself moves by up to 8 degrees within
    a month. Places more than :data:`SHIELDED_ZONE` behind it belong to the shielded zone."""
    lat, lon = np.radians(lat), np.radians(lon)
    return np.degrees(np.arccos(np.clip(np.cos(lat) * np.cos(lon), -1, 1))) - 90


def _around(fc, height, world, permittivity, pol):
    """Loss in dB per degree behind the edge, and what is to be added: ITU-R P.526-16, section 3.2, for a transmitter that is infinitely far away."""
    a, e = _world(world).radius, complex(permittivity)
    k = 0.36 * (a * fc / 1e9) ** (-1 / 3) * abs(e - 1) ** -0.5 * (abs(e) if pol == "vertical" else 1)
    b = (1 + 1.6 * k ** 2 + 0.67 * k ** 4) / (1 + 4.5 * k ** 2 + 1.53 * k ** 4)
    y = 2 * b * b * (math.pi ** 2 * fc ** 2 / (_C ** 2 * a)) ** (1 / 3) * np.asarray(height, float)
    gain = np.where(y > 2, 17.6 * np.sqrt(np.maximum(y - 1.1, 0)) - 5 * np.log10(np.maximum(y - 1.1, 0.1)) - 8, 20 * np.log10(np.maximum(y + 0.1 * y ** 3, 1e-9)))
    return 17.6 * b * (math.pi * a * fc / _C) ** (1 / 3) * math.pi / 180, -3 - np.maximum(gain, 2 + 20 * math.log10(k))


def shielding_db(fc: float, beyond, height=0.0, world="moon", permittivity: complex = 7.0, pol: str = "vertical"):
    """How many dB a world takes from a wave from far away, such as radio noise of the Earth, at a place ``beyond`` degrees behind its edge
    (:func:`beyond_edge`) and ``height`` m over the ground::

        planets.shielding_db(30e6, 3)                 # the far side of the Moon is quiet: 101 dB
        planets.quiet_from(30e6, loss_db=80)          # 80 dB are reached 2.1 degrees behind the edge

    The wave creeps around the smooth ball. The formula is that of Recommendation ITU-R P.526-16, section 3.2, taken to a transmitter at infinity. From 30 kHz to 1 MHz it
    stays within 5 dB of the exact solution for a ball (:func:`propagon.fullwave.mie.sphere_dipole`), on the ground and up to 100 km over it. Computer simulations of the
    Moon by others (Bassett et al. 2020, arXiv:2003.03468) found the same zone of 80 dB, within 2 degrees of its whole width from 100 kHz on, and hills changed their field by
    a few dB. For places just behind hills use :class:`~propagon.fullwave.TerrainWave`. The sheath of electrons over the ground, which acts below about 200 kHz, is not included.

    ``permittivity``: 7 for solid rock, which long waves reach; soil of 3 shields 2 to 3 dB more. ``pol``: ``"vertical"`` waves creep furthest. Waves of a
    satellite or a rover behind the edge are not shielded at all."""
    each, extra = _around(fc, height, world, permittivity, pol)
    return np.maximum(each * np.asarray(beyond, float) + extra, 0.0)


def quiet_from(fc: float, loss_db: float = 80.0, height=0.0, world="moon", permittivity: complex = 7.0, pol: str = "vertical"):
    """Degrees behind the edge of a world from which on it takes at least ``loss_db`` from a wave from far away (:func:`shielding_db`)."""
    each, extra = _around(fc, height, world, permittivity, pol)
    return np.maximum((loss_db - extra) / each, 0.0)


# ---- magnetic rock of Mars -------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _mars_rock():
    q = json.loads((Path(__file__).parent / "data" / "mars_field.json").read_text(encoding="utf-8"))
    g, h = np.zeros((2, q["degree"] + 1, q["degree"] + 1))
    for n, (a, b) in enumerate(zip(q["g"], q["h"]), 1):
        g[n, :n + 1], h[n, :n + 1] = a, b
    return q["radius_m"], g * q["unit_nt"] * 1e-9, h * q["unit_nt"] * 1e-9


def mars_field(lat, lon, height=150e3):
    """Magnetic field of the rocks of Mars in tesla, shape ``(..., 3)``: towards north, east and down.

    Mars has no global field today, but old rock is still magnetic, most of all in the south near 180 degrees east: up to about 1.2e-6 T at
    150 km and 1e-5 T at the ground, where the Earth has 3 to 6e-5 T. A compass points another way at every place. ``lat`` and ``lon`` in degrees (planetocentric,
    east positive), ``height`` in m over the level of height 0; they may be arrays that fit together.

    Model of Langlais et al. (J. Geophys. Res. Planets 124, 2019), made from the measurements of Mars Global Surveyor and MAVEN
    from 90 km upwards. It shows nothing smaller than about 160 km, so trust it at the height of the ionosphere and not at the ground: the lander InSight
    measured about 2e-6 T where the model gives 3e-7 T, and the rover Zhurong 1e-8 to 3e-8 T where it gives 8e-8 T (Du et al., Nature Astronomy 7, 2023)."""
    lat, lon, height = np.broadcast_arrays(*(np.asarray(v, float) for v in (lat, lon, height)))
    a, g, h = _mars_rock()
    flat = np.clip(lat, -89.999, 89.999).ravel()
    r = MARS.equatorial_radius - (MARS.equatorial_radius - 3376200.0) * np.sin(np.radians(flat)) ** 2 + height.ravel()
    spots, which = np.unique(np.stack([flat, r]), axis=1, return_inverse=True)        # places that differ only in longitude share the sums over n
    c, s = np.sin(np.radians(spots[0])), np.cos(np.radians(spots[0]))                 # of the angle from the north pole
    m = np.arange(len(g))[:, None]
    before, now = np.zeros((2, len(g), len(c)))                                       # Schmidt's Legendre functions of the last two degrees
    now[0] = 1.0
    up, south, east = np.zeros((3, 2, len(g), len(c)))                                # factors of cos(m lon) and sin(m lon)
    for n in range(1, len(g)):
        old = np.sqrt(np.maximum((n - 1.0) ** 2 - m * m, 0))
        root = np.sqrt(np.maximum(float(n * n) - m * m, 0))
        new = np.where(m < n, ((2 * n - 1) * c * now - old * before) / np.maximum(root, 1.0), 0.0)
        new[n] = s * now[n - 1] * (1.0 if n == 1 else math.sqrt(1 - 0.5 / n))
        slope = (n * c * new - root * now) / s
        w = (a / spots[1]) ** (n + 2)
        for k, q in enumerate((g[n][:, None] * w, h[n][:, None] * w)):
            up[k] += (n + 1) * q * new
            south[k] -= q * slope
            east[k] += q * m * new / s
        before, now = now, new
    turn = m * np.radians(lon.ravel())
    cos, sin = np.cos(turn), np.sin(turn)
    which = np.ravel(which)
    b = [np.sum(cos * v[0][:, which] + sin * v[1][:, which], 0) for v in (up, south)] + [np.sum(sin * east[0][:, which] - cos * east[1][:, which], 0)]
    return np.stack([-b[1], b[2], -b[0]], -1).reshape(lat.shape + (3,))


# ---- the air of Mars -------------------------------------------------------------------
def _carbon_monoxide(f, P, T, ppm):
    """Loss in dB/km by the lines of carbon monoxide at 115.27 GHz and its multiples, up to 1.38 THz. Their strength follows from the dipole moment of 0.1098 D and
    the constants 57,635.97 and 0.1835 MHz of the molecule (within 1 % of JPL's catalogue). Their width in carbon dioxide, 2.9 MHz/hPa at 296 K, is our
    estimate, good to about 15 %: 1.3 times that in the air of the Earth."""
    h, k, B, D = 6.62607015e-34, 1.380649e-23, 57635.968e6, 0.1835e6
    J = np.arange(60)
    E = h * (B * J * (J + 1) - D * (J * (J + 1)) ** 2) / (k * T)
    j = J[:12]
    nu = 2 * B * (j + 1) - 4 * D * (j + 1) ** 3
    strength = 2 * math.pi ** 2 * nu / (3 * h * _C * 8.8541878128e-12) * (j + 1) * (0.1098 * 3.33564e-30) ** 2 * np.exp(-E[j]) * (1 - np.exp(-h * nu / (k * T)))
    strength = strength / ((2 * J + 1) * np.exp(-E)).sum()                             # m2 Hz for each molecule
    wide = 2.9e6 * P * (296 / T) ** 0.75
    doppler = nu / _C * math.sqrt(2 * math.log(2) * k * T / (28.01 * 1.66054e-27))
    wide = 0.535 * wide + np.sqrt(0.217 * wide ** 2 + doppler ** 2)                    # half width of both together
    v = f * 1e9
    shape = (v / nu) ** 2 * (wide / ((v - nu) ** 2 + wide ** 2) + wide / ((v + nu) ** 2 + wide ** 2)) / math.pi
    return float(4342.94 * 100 * P * ppm * 1e-6 / (k * T) * (strength * shape).sum())


class _ThinAir:
    """Gases of Mars. Carbon dioxide absorbs by collisions: 1.15e8 f^2 P^2 / T^5 dB/km
    (f in GHz, P in atm; Ho, Kaufman and Thaddeus, J. Chem. Phys. 45, 1966). Oxygen and water vapour:
    the lines of ITU-R P.676, with their share of the gas in place of that on Earth; lines of water are 1.6 times wider in
    carbon dioxide than in air (Regalia et al. 2019, quoted in arXiv:2411.11111). Carbon monoxide: its own lines."""

    def __init__(self, pressure_hpa, temperature_k, water_ppm, oxygen_ppm, monoxide_ppm=580.0):
        self.pressure_hpa, self.temperature_k, self.water_ppm, self.oxygen_ppm, self.monoxide_ppm = pressure_hpa, temperature_k, water_ppm, oxygen_ppm, monoxide_ppm

    def parts(self, fc):
        """Loss in dB/km by carbon dioxide, oxygen, water vapour and carbon monoxide."""
        from .absorption import _line_shape, _lines
        f, P, T = float(fc) / 1e9, self.pressure_hpa, self.temperature_k
        theta, (ox, wv) = 300.0 / T, _lines()
        fo, a1, a2, a3, a4, a5, a6 = ox.T
        S = a1 * 1e-7 * P * self.oxygen_ppm * 1e-6 / 0.2095 * theta ** 3 * np.exp(a2 * (1 - theta))
        df = np.sqrt((a3 * 1e-4 * P * theta ** (0.8 - a4)) ** 2 + 2.25e-6)
        oxygen = float((S * _line_shape(np.array([f]), fo, df, (a5 + a6 * theta) * 1e-4 * P * theta ** 0.8)).sum())
        fw, b1, b2, b3, b4, b5, b6 = wv.T
        e = P * self.water_ppm * 1e-6
        S = b1 * 1e-1 * e * theta ** 3.5 * np.exp(b2 * (1 - theta))
        df = b3 * 1e-4 * (1.6 * P * theta ** b4 + b5 * e * theta ** b6)
        df = 0.535 * df + np.sqrt(0.217 * df ** 2 + 2.1316e-12 * fw ** 2 / theta)
        water = float((S * _line_shape(np.array([f]), fw, df, 0.0)).sum())
        return dict(carbon_dioxide=1.15e8 * f ** 2 * (P / 1013.25) ** 2 / T ** 5, oxygen=0.1820 * f * max(oxygen, 0.0), water=0.1820 * f * max(water, 0.0),
                    carbon_monoxide=_carbon_monoxide(f, P, T, self.monoxide_ppm))

    def optics(self, fc):
        from .particles import SCATTER_ANGLES, Optics
        z = np.zeros(len(SCATTER_ANGLES))
        return Optics.of(fc, sum(self.parts(fc).values()) * np.log(10) / 1e4, 0.0, z, z, z, z)


def mars_pressure(height: float = 0.0, season: float | None = None) -> float:
    """Pressure in hPa on Mars at ``height`` m of its maps (Gale crater -4500, Jezero crater -2570). ``season``: L_s in degrees
    (:func:`propagon.deepspace.mars_season`); without it, the mean over a year. In winter a part of the air freezes onto the poles: the pressure swings
    by 25 % and is lowest near 150, highest near 255 degrees.

    From the yearly curves of the two Viking landers (Tillman et al. 1993), as put together in arXiv:0903.3687, eq. 1 and Table II."""
    p = 5.477 * math.exp(-height / 10770.0)
    if season is None:
        return p

    def when(ls):                                                                      # share of the year since the closest point to the Sun
        half, e = math.radians((ls - 251.0 + 180) % 360 - 180) / 2, 0.0934
        E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(half), math.sqrt(1 + e) * math.cos(half))
        return (E - e * math.sin(E)) / (2 * math.pi)
    f = when(season) - when(330.2)
    return p * (1 + sum(a * math.sin(2 * math.pi * (k + 1) * f + math.radians(q)) for k, (a, q) in
                        enumerate(((0.704, 92.31), (0.582, -130.80), (0.108, -69.76), (0.062, -10.0), (0.015, 49.55)))) / 8.18)


def mars_air(pressure_hpa: float = 6.1, temperature_k: float = 210.0, water_ppm: float = 150.0, oxygen_ppm: float = 1610.0, monoxide_ppm: float = 580.0):
    """The air of Mars as a :class:`~propagon.volumes.Medium`. ``.loss_db(fc)`` gives dB per
    metre; ``.parts[0].parts(fc)`` the share of each gas in dB/km. Oxygen 0.161 % and carbon monoxide 0.058 %
    (Trainer et al., JGR Planets 124, 2019). For a place and a season take :func:`mars_pressure`."""
    from .volumes import Medium
    return Medium("air of Mars", _ThinAir(pressure_hpa, temperature_k, water_ppm, oxygen_ppm, monoxide_ppm))


def mars_dust(optical_depth: float = 0.5, radius_um: float = 1.5, permittivity: complex | None = None, scale_height: float = 11100.0):
    """Dust in the air of Mars as a :class:`~propagon.volumes.Medium`, from the
    ``optical_depth`` of the whole air in visible light that rovers measure: 0.3 to 1 on normal
    days, up to 8.5 in the storm of 2018 with grains of ``radius_um`` = 4.1 instead of 1.5
    (Chen-Chen et al., arXiv:2008.01968). The grains are solid basalt unless
    ``permittivity`` is given; some papers use 1.55 - 6.3j, which absorbs 50 times more."""
    from .volumes import Medium, _Equal
    r = radius_um * 1e-6
    share = 4 * r * optical_depth / scale_height / (3 * 2.7)                                   # 2.7: shadow of a grain over its size
    e = complex(_basalt(3.0, 19.0)) if permittivity is None else complex(permittivity)
    return Medium(f"dust, optical depth {optical_depth:g}", _Equal(2 * r, share / (4 / 3 * math.pi * r ** 3), e))


def dust_cloud(mass_g_m3: float, permittivity: complex | None = None, density: float = 3.0, radius_um: float = 1.5):
    """Dust of a given mass in the air as a :class:`~propagon.volumes.Medium`: ``mass_g_m3`` grams per cubic metre of grains of
    ``density`` g/cm3. For margins from older handbooks, which start from a mass: JPL Publication 02-5 takes 0.4 g/m3 over 10 km. It does not name the
    material; its 3 dB at 32 GHz need grains that absorb about 40 times more than basalt, and later papers use 1.55 - 6.3j.
    The whole storm of 2018 held about 50 g over every square metre, some 0.005 g/m3 near the ground."""
    from .volumes import Medium, _Equal
    r = radius_um * 1e-6
    e = complex(_basalt(3.0, 19.0)) if permittivity is None else complex(permittivity)
    return Medium(f"dust, {mass_g_m3:g} g/m3", _Equal(2 * r, mass_g_m3 * 1e-6 / density / (4 / 3 * math.pi * r ** 3), e))


def mars_zenith_loss_db(fc: float, elevation_deg: float = 90.0, optical_depth: float = 0.5, radius_um: float = 1.5, permittivity: complex | None = None,
                        scale_height: float = 11100.0, height: float = -1200.0, season: float | None = None, water_ppm: float = 150.0) -> dict:
    """What the whole air of Mars takes from a wave between a place at ``height`` m and space, at ``elevation_deg`` above 10 degrees: ``gas`` and ``dust``
    in dB. The dust thins out over ``scale_height`` m. The gas is summed over layers of 1 km up to 90 km, 214 K at the bottom and 2 K colder with each km down
    to 140 K. ``height`` and ``season`` as in :func:`mars_pressure`; the default is a place with 6.1 hPa.

    Below 50 GHz only water counts, in a line at 22.235 GHz that is some 10 MHz wide: about 0.1 dB straight up in its middle, and less than 0.0003 dB farther than 0.25 GHz from it.
    A curve over the frequency needs 22.23508 GHz among its points, or it misses the line."""
    way = 1 / math.sin(math.radians(elevation_deg))
    p, gas = mars_pressure(height, season), 0.0
    for km in range(90):
        t = max(214.0 - 2.0 * (km + 0.5), 140.0)
        fall = 3.71 * 1000 / (191.8 * t)                                               # weight of the layer over its pressure
        gas += sum(_ThinAir(p * math.exp(-fall / 2), t, water_ppm, 1610.0).parts(fc).values())
        p *= math.exp(-fall)
    return dict(gas=gas * way, dust=float(mars_dust(optical_depth, radius_um, permittivity, scale_height).loss_db(fc)) * scale_height * way)


def mars_clouds(fc: float, water_ice: float = 5.0, snow: float = 1.0, frost: float = 0.0, elevation_deg: float = 90.0) -> dict:
    """What the weather of Mars takes from a wave besides dust: a dict with ``water_ice``, ``snow`` and ``frost`` in dB.

    ``water_ice``: grams in a cloud over each square metre, up to 5 above the lander Phoenix (Dickinson et al. 2010, doi 10.1029/2010GL044317), as crystals of
    40 um. ``snow``: optical depth of the dry ice (carbon dioxide) that falls near the poles in winter, up to about 1 (Hayne et al. 2012,
    doi 10.1029/2011JE004040), as grains of 50 um. Neither reaches a thousandth of a dB below 40 GHz, and no rain falls on Mars. ``frost``: metres of solid dry ice on top of the
    antenna. This is the only weather besides dust that can matter: above 80 degrees of latitude 1.5 to 2 m pile up in winter (measured by the laser of Mars Global Surveyor). Solid
    dry ice has a permittivity of 2.26 and a loss tangent below 0.005, the limit of the measurement (2.2 to 12 GHz, Simpson et al. 1980, doi
    10.1029/JB085iB10p05481): snow and frost are upper limits. The Moon has no weather."""
    from .dielectrics import ice
    from .volumes import Medium, _Equal
    way, dry = 1 / math.sin(math.radians(elevation_deg)), 2.26 * (1 - 0.005j)

    def fall(r, volume, e):                                                            # grains of radius r, volume in m over the ground
        return float(Medium("ice", _Equal(2 * r, volume / 1000 / (4 / 3 * math.pi * r ** 3), e)).loss_db(fc)) * 1000 * way
    deep = 20 * math.log10(math.e) * 2 * math.pi * fc / _C * -np.sqrt(dry).imag
    return dict(water_ice=fall(20e-6, water_ice / 917e3, complex(ice(fc, -60))), snow=fall(50e-6, 4 / 3 * 50e-6 * snow / 2, dry), frost=float(deep * frost))


# ---- temperatures and noise ------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def lunar_temperature(latitude: float = 0.0, months: int = 8, scale: float = 0.06):
    """Temperature of flat lunar ground over a day of 29.5 Earth days.

    Returns ``hour (24,)`` of the lunar day (12: noon), ``depth (N,)`` in m and
    ``T (24, N)`` in K. The heat equation with the parameters of Hayne et al. (JGR Planets
    122, 2017, Table A1); ``scale``: over which depth in m the soil gets dense. Over a year the Sun moves by 1.54 degrees north and south, which changes the mean of the year
    by less than 1 K up to 88 degrees of latitude. Closer to a pole the ground is taken as at 88.5 degrees: 4 K above the mean of a real year at the pole itself.

    The ground below half a metre needs hundreds of lunar days to settle. After each of the first ``months / 2`` days the temperatures are therefore set to the
    profile in which the mean flow at every depth is the heat from inside the Moon: 8 days then agree with 700 within 0.05 K."""
    P, S, sigma, steps, inside = 2.55024e6, 1361.0, 5.670374419e-8, 1800, 0.018
    c = np.array([-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9])
    d = np.r_[0, np.cumsum(0.006 * 1.16 ** np.arange(24))]                                      # layers grow with depth, to 1.3 m
    rho = 1800 - 700 * np.exp(-d / scale)
    kc = 3.4e-3 - (3.4e-3 - 7.4e-4) * (1800 - rho) / 700
    gap, lat = np.diff(d), math.radians(latitude)
    thick = np.r_[gap[0] / 2, (gap[1:] + gap[:-1]) / 2, gap[-1] / 2]
    T = np.full(len(d), max(255.0 * max(math.cos(lat), 0.02) ** 0.25, 60.0))
    up = np.maximum(max(math.cos(lat), 0.0269) * np.cos(2 * math.pi * np.arange(steps) / steps), 0.0)      # starts at noon; 0.0269: sine of 1.54 degrees
    a = np.arccos(up)
    sun = S * up * np.maximum(1 - (0.12 + 0.06 * (a / (math.pi / 4)) ** 3 + 0.25 * (a / (math.pi / 2)) ** 8), 0.0)
    dt, hours = P / steps, np.zeros((24, len(d)))
    for month in range(months):
        mean, lead = np.zeros(len(gap)), np.zeros(len(gap))
        for n in range(steps):
            k = kc * (1 + 2.7 * (T / 350) ** 3)
            k = 0.5 * (k[1:] + k[:-1])
            flow = k * np.diff(T) / gap                                                          # upwards
            mean, lead = mean + flow, lead + k
            heat = np.r_[flow, inside] - np.r_[0.0, flow]
            cap = rho * thick * (c[0] + T * (c[1] + T * (c[2] + T * (c[3] + T * c[4]))))
            new = T + dt * heat / cap
            t = T[0]                                                                              # the top radiates: implicit, by Newton's method
            for _ in range(4):
                t -= (t - new[0] - dt / cap[0] * (sun[n] - 0.95 * sigma * t ** 4)) / (1 + dt / cap[0] * 4 * 0.95 * sigma * t ** 3)
            new[0] = t
            T = new
            if month == months - 1 and n % (steps // 24) == 0:
                hours[(12 + n // (steps // 24)) % 24] = T
        if month < months // 2:
            T = T + np.r_[0.0, np.cumsum((inside - mean / steps) * gap / (lead / steps))]
    return np.arange(24.0), d, hours


def ground_temperature(fc: float, world="moon", latitude: float = 0.0, hour: float = 12.0, soil=None, surface: float = 215.0,
                       elevation: float = 90.0) -> float:
    """Brightness temperature in K of the ground at ``fc``, seen at ``elevation`` degrees
    above it (90: from straight above), mean of both polarizations.

    Microwaves come from centimetres to metres below the surface, where the
    ground of the Moon keeps nearly the same temperature day and night.
    ``hour``: of the local day (12: noon). For Mars ``surface`` is the temperature of the ground.
    ``soil``: default :func:`martian_soil`, or :func:`lunar_soil` with the loss that Chang'E-2 saw (``model="radiometer"``).
    :func:`moon_brightness` gives the same for the Moon from a table, at once and for whole arrays."""
    w = _world(world)
    soil = soil or (lunar_soil(model="radiometer") if w is MOON else martian_soil())
    te, tm = soil.reflection(fc, np.array([float(elevation)]))
    seen = 1 - 0.5 * float(np.abs(te[0]) ** 2 + np.abs(tm[0]) ** 2)
    if w is not MOON:
        return seen * surface
    h, d, T = lunar_temperature(float(latitude))
    T = np.array([np.interp(hour % 24, np.r_[h, 24.0], np.r_[row, row[0]]) for row in T.T])
    z = np.geomspace(1e-4, 60.0, 400)
    into = np.sqrt(soil.permittivity(fc) - math.cos(math.radians(elevation)) ** 2)             # the wave is bent towards the vertical
    kappa = 2 * (2 * math.pi * fc / 299792458.0) * np.interp(z, np.r_[0, np.cumsum(soil.thickness)], np.abs(np.imag(into)))
    deep = np.exp(-np.r_[0, np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * np.diff(z))])
    # Below 1.3 m the heat from inside, 0.018 W/m2, warms the ground by 1.6 K per metre: the boreholes of Apollo 15 and 17 found a conductivity of
    # 0.009 to 0.013 W/m/K (Langseth et al., Proc. Lunar Sci. Conf. 7, 1976). Rock below 10 m leads heat a hundred times better.
    warm = np.where(z < d[-1], np.interp(z, d, T), T[-1] + (np.minimum(z, 10.0) - d[-1]) * 0.018 / 0.011)
    share = -np.diff(deep)
    return seen * float((share * 0.5 * (warm[1:] + warm[:-1])).sum() + (1 - deep[0] + deep[-1]) * warm[-1])


@functools.lru_cache(maxsize=1)
def _moon_table():
    q = json.loads((Path(__file__).parent / "data" / "moon_brightness.json").read_text(encoding="utf-8"))
    return {k: np.array(v, float) for k, v in q.items() if k != "note"}


def moon_brightness(fc: float, latitude=0.0, hour=12.0, elevation=90.0):
    """Brightness temperature in K of the Moon's ground at ``fc`` between 0.3 and 100 GHz, as :func:`ground_temperature`, but for whole arrays and at once,
    from the table ``data/moon_brightness.json`` (``tools/make_moon_brightness.py``).

    ``hour``: local time there, 12 is noon; ``elevation``: degrees over the ground under which it is seen (90: from above, 0: at the limb).
    Its mean over the disc and the month is 2 to 6 K below what radio telescopes found from 1 to 100 GHz, 210 to 226 K (Krotikov and Pelyushenko
    1987, Table 2 of arXiv:1312.5956); a later study has 233 K at 1.4 GHz, 13 K more. Flat ground: craters and slopes near the poles are warmer or colder."""
    t = _moon_table()
    x = float(np.interp(math.log(fc), np.log(1e9 * t["ghz"]), np.arange(len(t["ghz"]))))
    i = min(int(x), len(t["ghz"]) - 2)
    T, limb = ((1 - x + i) * t[k][i] + (x - i) * t[k][i + 1] for k in ("kelvin", "limb"))
    T = np.c_[T, T[:, :1]]
    y, h = np.broadcast_arrays(np.interp(np.abs(latitude), t["latitude"], np.arange(len(T))), np.asarray(hour, float) % 24)
    j, k = np.minimum(y.astype(int), len(T) - 2), np.minimum(h.astype(int), 23)
    out = sum(a * b * T[j + m, k + n] for m, a in ((0, 1 - y + j), (1, y - j)) for n, b in ((0, 1 - h + k), (1, h - k))) * np.interp(elevation, t["elevation"], limb)
    return float(out) if np.ndim(out) == 0 else out


# The whole disc of a planet as a radio telescope sees it: its radius in m, and GHz and K. Venus, Jupiter and Saturn: 8.4 GHz from JPL's table of the planets (Low-Noise
# Systems in the Deep Space Network, 2008, Table 2-4), above for Venus the VLA and others (Table 2 of arXiv:2304.07367), for Jupiter and Saturn WMAP
# (arXiv:1001.4731). Mars: WMAP at its mean distance from the Sun; at 8.4 GHz the VLA found 179 to 187 K (arXiv:1211.1300). Earth: mean over all longitudes
# of ITU-R P.372-16, Fig. 9, seen from 36,000 km.
DISCS = {
    "earth": dict(radius=6371.0e3, ghz=(1, 6, 16, 26, 36, 46, 51), kelvin=(145, 164, 182, 205, 215, 234, 251)),
    "mars": dict(radius=3389.5e3, ghz=(8.4, 22.85, 33.1, 40.8, 60.9, 93.3), kelvin=(185, 186.9, 188.2, 190.4, 195.2, 199.2)),
    "venus": dict(radius=6051.8e3, ghz=(8.4, 15, 22.4, 33, 43.4, 93.7), kelvin=(625, 554, 496, 453.6, 405, 355.6)),
    "jupiter": dict(radius=69911.0e3, ghz=(8.4, 22.85, 33.1, 40.8, 60.9, 93.3), kelvin=(152, 136.2, 147.2, 154.8, 165.6, 173.5)),
    "saturn": dict(radius=58232.0e3, ghz=(8.4, 22.85, 33.1, 40.8, 60.9, 93.3), kelvin=(155, 132, 141, 147, 156, 165)),
}


def disc_temperature(world, fc: float, sun_distance=None):
    """Brightness temperature in K of the whole disc of ``"mars"``, ``"earth"``, ``"venus"``, ``"jupiter"`` or ``"saturn"`` at ``fc``, as measured (:data:`DISCS`).
    Mars gets warmer near the Sun, by the square root of ``sun_distance`` (m): 170 K at its farthest and 187 K at its nearest. For the Moon see :func:`moon_brightness`."""
    name = str(getattr(world, "name", world)).lower()
    if name not in DISCS:
        raise ValueError(f"no measured temperature for {world!r}; one of {', '.join(DISCS)}")
    d = DISCS[name]
    t = float(np.interp(math.log(fc / 1e9), np.log(d["ghz"]), d["kelvin"]))
    if name != "mars" or sun_distance is None:
        return t if sun_distance is None or np.ndim(sun_distance) == 0 else np.full(np.shape(sun_distance), t)
    out = t * np.sqrt(1.5237 * 1.495978707e11 / np.asarray(sun_distance, float))
    return float(out) if np.ndim(out) == 0 else out


def sky_temperature(fc: float, percentile: float = 50.0) -> float:
    """Brightness temperature in K of the sky without air: the galaxy (25.2 K at 408 MHz
    for half of the sky, 17.1 K for its darkest tenth, 54.8 K for all but the brightest tenth;
    Braun et al., arXiv:1912.12699) and the 2.7 K from the beginning of the universe."""
    t = math.exp(np.interp(percentile, [10, 50, 90], np.log([17.1, 25.2, 54.8])))
    return t * (408e6 / fc) ** 2.75 + 2.725


def antenna_temperature(fc: float, world="moon", ground_share: float = 0.5, latitude: float = 0.0, hour: float = 12.0) -> float:
    """Noise temperature in K that an antenna picks up when ``ground_share`` of its
    sensitivity falls on the ground and the rest on the sky (0.5: a whip or an antenna that looks to the horizon)."""
    return ground_share * ground_temperature(fc, world, latitude, hour) + (1 - ground_share) * sky_temperature(fc)
