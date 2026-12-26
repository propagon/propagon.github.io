"""Full-wave accuracy (7.1 to 8.0): Maxwell's equations solved on antennas, on
the objects close to a link and inside walls, joined to the ray tracer.

>>> from propagon import fullwave as fw
>>> body, port = fw.dipole(0.047, radius=0.0002)                    # half a wavelength at 3 GHz
>>> s = fw.Model(body, port).solve(3e9)
>>> s.impedance(), s.pattern_array("gain").gain_dbi()                # ohm, dBi
>>> tx = pg.Transmitter(position=(0, 0, 10), array=s.pattern_array())   # use it anywhere in Propagon

>>> person = fw.FullWaveObject(fw.cylinder(0.15, 1.7, 0.05, squash=0.6, material=40 - 15j), 0.9e9, position=(5, 0, 0.9))
>>> paths = fw.trace_with_objects(rt, tx_pos, rx_pos, person, 0.9e9)     # an object in a traced scene

>>> fw.wall_material("hollow-blocks", fw.hollow_blocks())             # a wall with holes, now a material of a scene
>>> fw.hollow_blocks().solve(3.5e9, theta=40).orders()                # where such a wall sends the power

>>> w = fw.TerrainWave(x, z, 2.4e9, height=10, ground="medium-dry-ground")   # the wave over hills, from a mast of 10 m
>>> w.loss_db(3000.0, 1.5)                                            # loss over free space, 3 km away behind them

The ray tracer treats a wall or a car as large and flat, and an antenna as a
pattern measured in empty space. Both break down for bodies about as large as
the wavelength: a hand around a phone, a mirror next to an antenna, a lamp post,
a person at the edge of a beam. Here the currents on such bodies are solved
exactly (:mod:`~propagon.fullwave.mom`), and the result goes back into the ray
tracer as an antenna pattern (:meth:`~propagon.fullwave.mom.Solution.pattern_array`)
or as an object that scatters every traced path
(:mod:`~propagon.fullwave.join`).

Many walls are not solid either: blocks have holes, light walls have studs,
concrete has bars, windows have coatings with fine lines. They repeat every few
centimetres, and one period is solved by finite elements
(:mod:`~propagon.fullwave.cell`). The result is a material of the ray tracer
(:mod:`~propagon.fullwave.walls`), or the pattern of one element inside a large
antenna panel (:meth:`~propagon.fullwave.cell.Cell.element_pattern`).

Ground is a third case. Antennas on it or just above it need the field over flat
layers (:mod:`~propagon.fullwave.ground`), and hills bend and shadow waves in ways
that rays on a height map miss: :mod:`~propagon.fullwave.overland` solves the
wave over a slice of terrain, on a round planet, for kilometres at a time, and
:mod:`~propagon.fullwave.landcover` does it with trees, hedges and houses on the
ground.

Modules: :mod:`~propagon.fullwave.mom` (method of moments), :mod:`~propagon.fullwave.fast`
(the same for large metal bodies, without the full matrix), :mod:`~propagon.fullwave.shapes`
(meshes and antennas), :mod:`~propagon.fullwave.join` (ray tracer),
:mod:`~propagon.fullwave.cell` (finite elements for one period),
:mod:`~propagon.fullwave.walls` (walls and windows as materials),
:mod:`~propagon.fullwave.ground` (antennas on layered ground),
:mod:`~propagon.fullwave.overland` (waves over hills),
:mod:`~propagon.fullwave.landcover` (hills with trees and houses), :mod:`~propagon.fullwave.mie`
(exact spheres), :mod:`~propagon.fullwave.integrals`,
:mod:`~propagon.fullwave.kernels` (compiled filling with numba).

Size: the full matrix takes 16 ``N^2`` bytes for ``N`` unknowns. With ten mesh
edges per wavelength a metal surface of 20 square wavelengths has about 7,000
unknowns and takes under a minute on four cores. Larger metal bodies are solved
without the matrix: a car with 60,000 unknowns needs about 1 GB.
"""
from . import cell, creeping, edges, fast, ground, integrals, join, kernels, landcover, mie, mom, overland, platforms, shapes, walls  # noqa: F401
from .cell import *  # noqa: F401,F403
from .creeping import *  # noqa: F401,F403
from .edges import *  # noqa: F401,F403
from .ground import *  # noqa: F401,F403
from .join import *  # noqa: F401,F403
from .landcover import *  # noqa: F401,F403
from .mom import *  # noqa: F401,F403
from .overland import *  # noqa: F401,F403
from .platforms import *  # noqa: F401,F403
from .shapes import *  # noqa: F401,F403
from .walls import *  # noqa: F401,F403
