"""Movable scene objects: cars, buses, drones or any mesh, with velocities (2.6).

A :class:`SceneObject` is a shape in its own local frame (an extruded footprint
or a triangle mesh) placed in a :class:`~propagon.scene.Scene` with a
``position``, an ``orientation`` (yaw, pitch, roll in degrees, the TR 38.901
rotation of :func:`propagon.geometry.rotation_matrix`), a ``scale``, a
``material``, a ``velocity`` (m/s) and an ``angular_velocity`` (rad/s about the
object's position). Changing the position, orientation, scale or material
updates the scene; ray tracers built on the scene see the change at their next
trace. Velocities do not move anything by themselves: they give the Doppler
shift of every path that touches the object (:attr:`propagon.raytrace.Paths.doppler`),
and :meth:`propagon.scene.Scene.step` moves the objects along them.

An upright extruded shape (pitch and roll zero) stays a prism, so its corners
and roof edges diffract like a building's. A tilted prism or a mesh has no
diffracting edges (reflection, refraction and scattering only), as for meshes
added with :meth:`~propagon.scene.Scene.add_mesh`.

Shapes: :func:`box`, :func:`car`, :func:`van`, :func:`bus`, :func:`truck` and
:func:`drone` are boxes of typical outer dimensions with a metal default
material; :func:`mesh_object` wraps any (vertices, faces) mesh.
"""
from __future__ import annotations

import numpy as np

from .geometry import rotation_matrix
from .materials import get_material

_GEOMETRY = {"position", "orientation", "scale", "material", "footprint", "height", "base",
             "vertices", "faces"}


class SceneObject:
    """A movable object. Build one with :func:`box`, :func:`car`, ... or
    :func:`mesh_object` and add it with :meth:`propagon.scene.Scene.add_object`."""

    def __init__(self, name="", footprint=None, height=1.0, base=0.0, vertices=None, faces=None,
                 material="itu-metal", position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0),
                 scale=1.0, velocity=(0.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0)):
        object.__setattr__(self, "_scene", None)
        if (footprint is None) == (vertices is None):
            raise ValueError("give either a footprint (extruded shape) or vertices and faces (mesh)")
        self.name = str(name)
        self.footprint = None if footprint is None else np.asarray(footprint, float).reshape(-1, 2)
        self.height, self.base = float(height), float(base)
        self.vertices = None if vertices is None else np.asarray(vertices, float).reshape(-1, 3)
        self.faces = None if faces is None else np.asarray(faces, int).reshape(-1, 3)
        self.material = material
        self.position = position
        self.orientation = orientation
        self.scale = scale
        self.velocity = velocity
        self.angular_velocity = angular_velocity

    def __setattr__(self, key, value):
        if key in ("position", "orientation", "velocity", "angular_velocity"):
            value = np.asarray(value, float).reshape(3).copy()
        elif key == "scale":
            value = np.broadcast_to(np.asarray(value, float), (3,)).copy()
            if np.any(value <= 0):
                raise ValueError("scale must be positive")
        elif key == "material":
            value = get_material(value)
        object.__setattr__(self, key, value)
        if key in _GEOMETRY and self._scene is not None:
            self._scene._touch(static=False)

    # ------------------------------------------------------------------ #
    @property
    def is_prism(self) -> bool:
        """True when the object is an upright extruded shape (diffracting edges)."""
        return self.footprint is not None and abs(self.orientation[1]) < 1e-12 and abs(self.orientation[2]) < 1e-12

    @property
    def rotation(self) -> np.ndarray:
        """Local-to-global rotation matrix ``(3, 3)``."""
        return rotation_matrix(*self.orientation)

    def world_footprint(self) -> np.ndarray:
        """Footprint ``(N, 2)`` in scene coordinates (upright prisms)."""
        p = self.footprint * self.scale[:2]
        R = self.rotation[:2, :2]
        return p @ R.T + self.position[:2]

    def world_prism(self):
        """``(footprint, base, height)`` in scene coordinates of an upright prism."""
        return (self.world_footprint(), self.position[2] + self.base * self.scale[2],
                self.height * self.scale[2])

    def local_triangles(self) -> np.ndarray:
        if self.vertices is not None:
            return self.vertices[self.faces]
        from .scene import Building
        return Building(self.footprint, self.height, self.base).triangles()[0]

    def world_triangles(self) -> np.ndarray:
        """Triangles ``(K, 3, 3)`` in scene coordinates."""
        t = self.local_triangles() * self.scale
        return t @ self.rotation.T + self.position

    def underside(self) -> np.ndarray:
        """Triangles of the bottom of an extruded shape in scene coordinates. The scene
        adds them while the object hangs in the air."""
        from .scene import Building
        return (Building(self.footprint, self.height, self.base).underside() * self.scale) @ self.rotation.T + self.position

    def point_velocity(self, points) -> np.ndarray:
        """Velocity ``(N, 3)`` of the object's material points at ``points``:
        ``velocity + angular_velocity x (point - position)``."""
        p = np.atleast_2d(np.asarray(points, float))
        return self.velocity + np.cross(self.angular_velocity, p - self.position)

    @property
    def moving(self) -> bool:
        return bool(np.any(self.velocity != 0) or np.any(self.angular_velocity != 0))

    def step(self, dt: float):
        """Move for ``dt`` seconds at constant ``velocity`` and ``angular_velocity``.
        The velocity turns with the object, so a car with a yaw rate drives
        along a circular arc (exact for any ``dt``)."""
        dt = float(dt)
        w = self.angular_velocity
        wn = float(np.linalg.norm(w))
        ang = wn * dt
        if ang > 0:
            k = w / wn
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Rw = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            # integral of the turning velocity over the step
            J = dt * np.eye(3) + (1 - np.cos(ang)) / wn * K + (dt - np.sin(ang) / wn) * K @ K
            disp = J @ self.velocity
            R = Rw @ self.rotation
            object.__setattr__(self, "velocity", Rw @ self.velocity)
            self.orientation = _angles_of_rotation(R)
            self.position = self.position + disp
        elif np.any(self.velocity != 0):
            self.position = self.position + self.velocity * dt

    def copy(self, **kw) -> SceneObject:
        d = dict(name=self.name, footprint=self.footprint, height=self.height, base=self.base,
                 vertices=self.vertices, faces=self.faces, material=self.material, position=self.position,
                 orientation=self.orientation, scale=self.scale, velocity=self.velocity,
                 angular_velocity=self.angular_velocity)
        d.update(kw)
        return SceneObject(**d)

    def __repr__(self):
        kind = "prism" if self.footprint is not None else f"mesh ({len(self.faces)} triangles)"
        return (f"SceneObject({self.name!r}, {kind}, {self.material.name}, position={np.round(self.position, 2).tolist()}, "
                f"velocity={np.round(self.velocity, 2).tolist()})")


def _angles_of_rotation(R) -> np.ndarray:
    """(yaw, pitch, roll) in degrees of a rotation matrix (TR 38.901 convention)."""
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:                                            # gimbal lock: put everything in yaw
        yaw = np.arctan2(-R[0, 1], R[1, 1])
        roll = 0.0
    out = np.rad2deg([yaw, pitch, roll])
    out[np.abs(out) < 1e-12] = 0.0
    return out


def box(length=4.5, width=1.8, height=1.5, name="box", material="itu-metal", **kw) -> SceneObject:
    """An upright box, ``length`` along the local x axis (the heading), centred
    on the position in x and y, from the position's height up."""
    L, W = float(length) / 2, float(width) / 2
    return SceneObject(name, footprint=[[-L, -W], [L, -W], [L, W], [-L, W]], height=height,
                       material=material, **kw)


def car(name="car", **kw) -> SceneObject:
    """A passenger car: 4.5 by 1.8 by 1.5 m metal box."""
    return box(4.5, 1.8, 1.5, name=name, **kw)


def van(name="van", **kw) -> SceneObject:
    """A van: 5.5 by 2.0 by 2.5 m metal box."""
    return box(5.5, 2.0, 2.5, name=name, **kw)


def bus(name="bus", **kw) -> SceneObject:
    """A city bus: 12 by 2.55 by 3.2 m metal box."""
    return box(12.0, 2.55, 3.2, name=name, **kw)


def truck(name="truck", **kw) -> SceneObject:
    """A truck: 16.5 by 2.55 by 4.0 m metal box."""
    return box(16.5, 2.55, 4.0, name=name, **kw)


def drone(name="drone", **kw) -> SceneObject:
    """A small drone body: 0.5 by 0.5 by 0.2 m metal box."""
    return box(0.5, 0.5, 0.2, name=name, **kw)


def mesh_object(vertices, faces, name="mesh", material="itu-metal", **kw) -> SceneObject:
    """Any triangle mesh (``vertices (V, 3)`` in the object's frame, ``faces (F, 3)``)."""
    return SceneObject(name, vertices=vertices, faces=faces, material=material, **kw)
