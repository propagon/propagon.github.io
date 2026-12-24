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
import math

import numpy as np

from .terrain import MapProjection, Terrain, coarser_copy, geotiff_info, sample_map

__all__ = ["World", "EARTH", "MOON", "MARS", "HeightMap", "HEIGHT_MAPS", "fetch_heights", "fetch_profile", "skyline", "travel", "lunar_soil", "martian_soil",
           "regolith", "mars_air", "mars_dust", "lunar_temperature", "ground_temperature", "sky_temperature", "antenna_temperature"]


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
    ``copies``: the file also holds coarser copies, so that large areas are read quickly."""

    world: str
    spacing: float
    url: str
    covers: str
    credit: str
    copies: bool = False


_S3 = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
_LOLA, _MOLA = "NASA/GSFC/MIT, Lunar Orbiter Laser Altimeter", "NASA/GSFC, Mars Orbiter Laser Altimeter"
HEIGHT_MAPS = {
    "moon-118m": HeightMap("moon", 118.45, _S3 + "Lunar_LRO_LOLA_Global_LDEM_118m_Mar2014.tif", "the whole Moon", _LOLA),
    "moon-59m": HeightMap("moon", 59.225, _S3 + "LolaKaguya_Topo/Lunar_LRO_LOLAKaguya_DEMmerge_60N60S_512ppd.tif",
                          "60 degrees south to 60 degrees north", _LOLA + " and JAXA, SELENE Terrain Camera"),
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
    "gale-1m": HeightMap("mars", 1.0, _S3 + "MSL_Gale_DEM_Mosaic_1m_v3.tif", "Curiosity's part of Gale crater",
                         "NASA/JPL-Caltech/University of Arizona, HiRISE; USGS"),
}
_INFO: dict = {}


def _info(name):
    if name not in _INFO:
        _INFO[name] = geotiff_info(HEIGHT_MAPS[name].url)
    return _INFO[name]


def _choose(world, lat, lon, spacing, source, skip=None):
    """The map to use: the coarsest that is fine enough, else the finest that covers the places."""
    if source is not None:
        if source not in HEIGHT_MAPS and not str(source).lower().endswith((".tif", ".tiff")):
            raise ValueError(f"unknown height map {source!r}; one of {', '.join(HEIGHT_MAPS)} or the path of a GeoTIFF")
        return source
    names = sorted((n for n, m in HEIGHT_MAPS.items() if m.world == world.name.lower()), key=lambda n: -HEIGHT_MAPS[n].spacing)
    if not names:
        raise ValueError(f"no height maps of {world.name} here; for the Earth use propagon.terrain.fetch_dem")
    fits = [n for n in names if n != skip and _covered(_info(n), lat, lon).all()]
    if not fits:
        raise ValueError("no height map covers this place")
    fine = [n for n in fits if spacing is not None and HEIGHT_MAPS[n].spacing <= spacing * 1.001]
    return ([n for n in fine if HEIGHT_MAPS[n].copies] or fine or fits[-1:])[0]


def _spacing(info) -> float:
    return info["dx"] * info["metres"]


def _covered(info, lat, lon):
    """Which places lie on a map, a few of its pixels from the edge."""
    x, y = MapProjection(info).to_map(np.asarray(lat, float), np.asarray(lon, float))
    c, r = (x - info["x0"]) / info["dx"], (info["y0"] - y) / info["dy"]
    return (c > 3) & (r > 3) & (c < info["width"] - 3) & (r < info["height"] - 3)


def _heights(source, lat, lon, cache_dir, spacing=None, inside=False):
    """Heights from a map; ``inside``: NaN for places outside of it."""
    from .scene import _default_cache

    known = source in HEIGHT_MAPS
    src, info = (HEIGHT_MAPS[source].url, _info(source)) if known else (source, geotiff_info(source))
    info, cache_dir = coarser_copy(src, info, spacing), cache_dir or (_default_cache("planets") if known else None)
    if not inside:
        return sample_map(src, lat, lon, info, cache_dir)
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    out, on = np.full(lat.shape, np.nan), _covered(info, lat, lon)
    if on.any():
        out[on] = sample_map(src, lat[on], lon[on], info, cache_dir)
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
    far ground from coarser ones. Near the poles nothing outside the map of the
    polar region is read. Returns the azimuths and the angles."""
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
        out = np.isnan(z)
        if known and out.any() and np.abs(la).max() < 80:                   # the global maps are slow to read near the poles
            z[out] = _heights(_choose(w, la[out], lo[out], max(step, 100.0), None, near), la[out], lo[out], cache_dir, step)
        up = np.degrees(np.arctan2((R + z) * np.cos(r / R) - eye, (R + z) * np.sin(r / R)))
        top = np.fmax(top, np.where(np.isnan(up), -90.0, up).max(1))
        start, step = stop, 4 * step
    return az, top


# ---- the ground ------------------------------------------------------------------------
_SOLID = 1.919                                                             # permittivity of lunar material of 1 g/cm3 (Olhoeft and Strangway 1975)


def _basalt(density, iron_titanium):
    """Permittivity of dry basaltic soil or rock: ``density`` in g/cm3, share of
    FeO + TiO2 in weight percent (Olhoeft and Strangway, Earth Planet. Sci. Lett. 24, 1975)."""
    density = np.asarray(density, float)
    e = _SOLID ** density
    return e - 1j * e * 10 ** (0.038 * iron_titanium + 0.312 * density - 3.260)


def lunar_soil(iron_titanium: float = 8.0, rock: float | None = None, name: str | None = None):
    """The ground of the Moon: dust on top, packed harder with every centimetre.

    The density rises from 1.1 to 1.8 g/cm3 with a scale of 7 cm (Hayne et al.,
    JGR Planets 122, 2017), and permittivity and loss follow density and the share
    ``iron_titanium`` of FeO + TiO2 in weight percent: about 5 to 8 in the bright
    highlands and at the poles, 15 to 26 in the dark plains. ``rock``: depth in m
    of solid basalt below. Returns a :class:`~propagon.fullwave.LayeredGround`."""
    from .fullwave.ground import LayeredGround

    def eps(z):
        return _basalt(1.80 - 0.70 * np.exp(-np.asarray(z) / 0.07), iron_titanium)
    return LayeredGround.from_profile(eps, 0.4, 16, name or "lunar soil", below=[] if rock is None else [(float(rock), complex(_basalt(3.0, iron_titanium)))])


def martian_soil(permittivity: float = 3.6, loss_tangent: float = 0.0087, rock: float | None = None, name: str | None = None):
    """The ground of Mars: sand and dust with ``permittivity`` 3.6 and a loss
    tangent of 0.0060 to 0.0114, as the radar of the rover Zhurong measured in the
    upper 5 m of Utopia Planitia (Geophys. Res. Lett. 50, July 2023). The radar of
    Perseverance found 0.014 (Q = 70) in the floor of Jezero crater. ``rock``:
    depth in m of solid basalt below. Returns a :class:`~propagon.fullwave.LayeredGround`."""
    from .fullwave.ground import LayeredGround
    soil = complex(permittivity, -permittivity * loss_tangent)
    return LayeredGround([(soil, None)] if rock is None else [(soil, float(rock)), (complex(_basalt(3.0, 19.0)), None)], name or "Martian soil")


def regolith(world):
    """The usual ground of a world as a material: ``"lunar-regolith"`` or ``"martian-regolith"``."""
    from .materials import MATERIALS
    key = {"moon": "lunar-regolith", "mars": "martian-regolith"}[_world(world).name.lower()]
    if key not in MATERIALS:
        {"lunar-regolith": lunar_soil, "martian-regolith": martian_soil}[key]().material(key)
    return MATERIALS[key]


# ---- the air of Mars -------------------------------------------------------------------
class _ThinAir:
    """Gases of Mars. Carbon dioxide absorbs by collisions: 1.15e8 f^2 P^2 / T^5 dB/km
    (f in GHz, P in atm; Ho, Kaufman and Thaddeus, J. Chem. Phys. 45, 1966). Oxygen and water vapour:
    the lines of ITU-R P.676, with their share of the gas in place of that on Earth."""

    def __init__(self, pressure_hpa, temperature_k, water_ppm, oxygen_ppm):
        self.pressure_hpa, self.temperature_k, self.water_ppm, self.oxygen_ppm = pressure_hpa, temperature_k, water_ppm, oxygen_ppm

    def parts(self, fc):
        """Loss in dB/km by carbon dioxide, oxygen and water vapour."""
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
        df = b3 * 1e-4 * (P * theta ** b4 + b5 * e * theta ** b6)
        df = 0.535 * df + np.sqrt(0.217 * df ** 2 + 2.1316e-12 * fw ** 2 / theta)
        water = float((S * _line_shape(np.array([f]), fw, df, 0.0)).sum())
        return dict(carbon_dioxide=1.15e8 * f ** 2 * (P / 1013.25) ** 2 / T ** 5, oxygen=0.1820 * f * max(oxygen, 0.0), water=0.1820 * f * max(water, 0.0))

    def optics(self, fc):
        from .particles import SCATTER_ANGLES, Optics
        z = np.zeros(len(SCATTER_ANGLES))
        return Optics.of(fc, sum(self.parts(fc).values()) * np.log(10) / 1e4, 0.0, z, z, z, z)


def mars_air(pressure_hpa: float = 6.1, temperature_k: float = 210.0, water_ppm: float = 150.0, oxygen_ppm: float = 1610.0):
    """The air of Mars as a :class:`~propagon.volumes.Medium`. ``.loss_db(fc)`` gives dB per
    metre; ``.parts[0].parts(fc)`` the share of each gas in dB/km. Oxygen: 0.161 %
    (Trainer et al., JGR Planets 124, 2019)."""
    from .volumes import Medium
    return Medium("air of Mars", _ThinAir(pressure_hpa, temperature_k, water_ppm, oxygen_ppm))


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


# ---- temperatures and noise ------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def lunar_temperature(latitude: float = 0.0, months: int = 6, scale: float = 0.06):
    """Temperature of flat lunar ground over a day of 29.5 Earth days.

    Returns ``hour (24,)`` of the lunar day (12: noon), ``depth (N,)`` in m and
    ``T (24, N)`` in K. The heat equation with the parameters of Hayne et al. (JGR Planets
    122, 2017, Table A1); ``scale``: over which depth in m the soil gets dense."""
    P, S, sigma, steps = 2.55024e6, 1361.0, 5.670374419e-8, 1800
    c = np.array([-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9])
    d = np.r_[0, np.cumsum(0.006 * 1.16 ** np.arange(24))]                                      # layers grow with depth, to 1.3 m
    rho = 1800 - 700 * np.exp(-d / scale)
    kc = 3.4e-3 - (3.4e-3 - 7.4e-4) * (1800 - rho) / 700
    gap, lat = np.diff(d), math.radians(latitude)
    thick = np.r_[gap[0] / 2, (gap[1:] + gap[:-1]) / 2, gap[-1] / 2]
    T = np.full(len(d), max(255.0 * max(math.cos(lat), 0.02) ** 0.25, 60.0))
    dt, hours = P / steps, np.zeros((24, len(d)))
    for n in range(months * steps):
        up = max(math.cos(lat) * math.cos(2 * math.pi * n / steps), 0.0)                         # starts at noon
        a = math.acos(up)
        sun = S * up * max(1 - (0.12 + 0.06 * (a / (math.pi / 4)) ** 3 + 0.25 * (a / (math.pi / 2)) ** 8), 0.0)
        k = kc * (1 + 2.7 * (T / 350) ** 3)
        flow = 0.5 * (k[1:] + k[:-1]) * np.diff(T) / gap                                          # upwards
        heat = np.r_[flow, 0.018] - np.r_[0.0, flow]
        cap = rho * thick * (c[0] + T * (c[1] + T * (c[2] + T * (c[3] + T * c[4]))))
        new = T + dt * heat / cap
        t = T[0]                                                                                  # the top radiates: implicit, by Newton's method
        for _ in range(4):
            t -= (t - new[0] - dt / cap[0] * (sun - 0.95 * sigma * t ** 4)) / (1 + dt / cap[0] * 4 * 0.95 * sigma * t ** 3)
        new[0] = t
        T = new
        if n >= (months - 1) * steps and (n - (months - 1) * steps) % (steps // 24) == 0:
            hours[(12 + (n - (months - 1) * steps) // (steps // 24)) % 24] = T
    return np.arange(24.0), d, hours


def ground_temperature(fc: float, world="moon", latitude: float = 0.0, hour: float = 12.0, soil=None, surface: float = 215.0,
                       elevation: float = 90.0) -> float:
    """Brightness temperature in K of the ground at ``fc``, seen at ``elevation`` degrees
    above it (90: from straight above), mean of both polarizations.

    Microwaves come from centimetres to metres below the surface, where the
    ground of the Moon keeps nearly the same temperature day and night.
    ``hour``: of the local day (12: noon). For Mars ``surface`` is the temperature of the ground."""
    w = _world(world)
    soil = soil or (lunar_soil() if w is MOON else martian_soil())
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
    warm = np.where(z < d[-1], np.interp(z, d, T), T[-1] + (z - d[-1]) * 0.018 / 6e-3)           # below: the heat that comes from inside
    share = -np.diff(deep)
    return seen * float((share * 0.5 * (warm[1:] + warm[:-1])).sum() + (1 - deep[0] + deep[-1]) * warm[-1])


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
