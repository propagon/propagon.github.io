"""Full-wave accuracy (7.1): Maxwell's equations solved on antennas and on the
objects close to a link, joined to the ray tracer.

>>> from propagon import fullwave as fw
>>> body, port = fw.dipole(0.047, radius=0.0002)                    # half a wavelength at 3 GHz
>>> s = fw.Model(body, port).solve(3e9)
>>> s.impedance(), s.pattern_array("gain").gain_dbi()                # ohm, dBi
>>> tx = pg.Transmitter(position=(0, 0, 10), array=s.pattern_array())   # use it anywhere in Propagon

>>> person = fw.FullWaveObject(fw.cylinder(0.15, 1.7, 0.05, squash=0.6, material=40 - 15j), 0.9e9, position=(5, 0, 0.9))
>>> paths = fw.trace_with_objects(rt, tx_pos, rx_pos, person, 0.9e9)     # an object in a traced scene

The ray tracer treats a wall or a car as large and flat, and an antenna as a
pattern measured in empty space. Both break down for bodies about as large as
the wavelength: a hand around a phone, a mirror next to an antenna, a lamp post,
a person at the edge of a beam. Here the currents on such bodies are solved
exactly (:mod:`~propagon.fullwave.mom`), and the result goes back into the ray
tracer as an antenna pattern (:meth:`~propagon.fullwave.mom.Solution.pattern_array`)
or as an object that scatters every traced path
(:mod:`~propagon.fullwave.join`).

Modules: :mod:`~propagon.fullwave.mom` (method of moments), :mod:`~propagon.fullwave.shapes`
(meshes and antennas), :mod:`~propagon.fullwave.join` (ray tracer),
:mod:`~propagon.fullwave.mie` (exact spheres), :mod:`~propagon.fullwave.integrals`,
:mod:`~propagon.fullwave.kernels` (compiled filling with numba).

Size: memory grows with the square of the number of unknowns ``N`` (16 ``N^2``
bytes). With ten mesh edges per wavelength a metal surface of 20 square
wavelengths has about 7,000 unknowns and takes under a minute on four cores.
"""
from . import integrals, join, kernels, mie, mom, shapes  # noqa: F401
from .join import *  # noqa: F401,F403
from .mom import *  # noqa: F401,F403
from .shapes import *  # noqa: F401,F403
