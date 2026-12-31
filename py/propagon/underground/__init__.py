"""Radio under the ground: tunnels, mines, caves and lava tubes, soil and rock.

* :mod:`~propagon.underground.shapes`: cross-sections of tunnels and the waves they guide;
* :mod:`~propagon.underground.line`: a tunnel with curves, junctions, trains and changes of its shape;
* :mod:`~propagon.underground.scatter`: what uneven walls scatter, around corners and late;
* :mod:`~propagon.underground.earth`: waves and magnetic fields through layers of soil and rock;
* :mod:`~propagon.underground.ground`: soils, rocks and the noise of lightning;
* :mod:`~propagon.underground.links`: radiating cables, coils, calls through the rock, buried sensors;
* :mod:`~propagon.underground.places`: ready-made places, from the metro of London to a settlement on Mars.

``from propagon import underground as ug`` gives all of it.
"""
from .shapes import *  # noqa: F401,F403
from .line import *  # noqa: F401,F403
from .earth import *  # noqa: F401,F403
from .ground import *  # noqa: F401,F403
from .links import *  # noqa: F401,F403
from .places import *  # noqa: F401,F403
