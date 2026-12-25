"""Diffuse scattering patterns for the ray tracer (2.5).

A pattern gives how the power that a surface element scatters diffusely is
spread over the half-space in front of it. Propagon follows the effective
roughness (ER) model of Degli-Esposti et al. (2007): the scattered power is
``S^2`` times the power that the element would reflect if it were smooth (``S^2
|R|^2`` times the incident power, with the reflection coefficient ``R`` of its
material at the angle of incidence), with the direction profile
``f(k_s)`` of the pattern, normalised so that it integrates to 1 over the
hemisphere. Three patterns are provided:

* :class:`LambertianPattern` - ``f`` proportional to ``cos(theta_s)``.
* :class:`DirectivePattern` - a lobe around the specular direction,
  ``((1 + cos psi_R) / 2) ** alpha_r``, where ``psi_R`` is the angle between
  the scattered and the specular direction.
* :class:`BackscatteringPattern` - the directive lobe (weight ``lambda_``) plus
  a lobe back towards the source, ``((1 + cos psi_I) / 2) ** alpha_i``, where
  ``psi_I`` is the angle between the scattered direction and the direction
  back to the source (weight ``1 - lambda_``).

The normalisation over the hemisphere is computed numerically for each
incidence angle (and tabulated), so every pattern conserves the scattered
power exactly, for any exponent.
"""
from __future__ import annotations

import numpy as np

__all__ = ["ScatteringPattern", "LambertianPattern", "DirectivePattern", "BackscatteringPattern",
           "get_pattern"]


def _hemisphere(n: int = 4096):
    """Equal-area points on the upper unit hemisphere (z > 0), weight 2 pi / n each."""
    i = np.arange(n) + 0.5
    z = 1.0 - i / n                                    # uniform in cos(theta): equal area
    r = np.sqrt(1.0 - z ** 2)
    ph = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[r * np.cos(ph), r * np.sin(ph), z], 2 * np.pi / n


class ScatteringPattern:
    """Base class. Subclasses implement :meth:`shape`, the unnormalised profile."""

    name = "pattern"

    def shape(self, cos_s, cos_r, cos_b):
        """Unnormalised profile from the cosines of the angles between the
        scattered direction and the surface normal (``cos_s``), the specular
        direction (``cos_r``) and the direction back to the source (``cos_b``)."""
        raise NotImplementedError

    def _table(self):
        if getattr(self, "_tab", None) is None:
            H, w = _hemisphere()
            th = np.linspace(0.0, np.pi / 2, 91)
            norm = np.empty(len(th))
            for k, t in enumerate(th):
                ki = np.array([np.sin(t), 0.0, -np.cos(t)])        # incoming, towards the surface
                kr = ki * np.array([1.0, 1.0, -1.0])               # specular direction
                norm[k] = np.sum(self.shape(H[:, 2], H @ kr, H @ -ki)) * w
            self._tab = (th, norm)
        return self._tab

    def __call__(self, ki, ks, n):
        """Normalised pattern ``f`` [1/sr] for incoming directions ``ki (M, 3)``
        (towards the surface), scattered directions ``ks (M, 3)`` (away from it)
        and unit normals ``n (M, 3)`` on the side of the scattered wave.
        ``f`` integrates to 1 over the hemisphere in front of the surface."""
        ki, ks, n = (np.atleast_2d(np.asarray(a, float)) for a in (ki, ks, n))
        cos_i = np.clip(-np.sum(ki * n, -1), 0.0, 1.0)
        kr = ki - 2 * np.sum(ki * n, -1, keepdims=True) * n
        cos_s = np.sum(ks * n, -1)
        val = self.shape(np.clip(cos_s, 0.0, 1.0), np.sum(ks * kr, -1), np.sum(ks * -ki, -1))
        th, norm = self._table()
        return np.where(cos_s > 0, val / np.interp(np.arccos(cos_i), th, norm), 0.0)

    def __repr__(self):
        return f"{type(self).__name__}()"


class LambertianPattern(ScatteringPattern):
    """``f = cos(theta_s) / pi`` (the 2.0 to 2.4 behaviour)."""

    name = "lambertian"

    def shape(self, cos_s, cos_r, cos_b):
        return cos_s

    def __call__(self, ki, ks, n):                     # exact, no table needed
        ks, n = np.atleast_2d(np.asarray(ks, float)), np.atleast_2d(np.asarray(n, float))
        return np.clip(np.sum(ks * n, -1), 0.0, None) / np.pi


class DirectivePattern(ScatteringPattern):
    """Lobe around the specular direction, ``((1 + cos psi_R) / 2) ** alpha_r``.
    Larger ``alpha_r`` gives a narrower lobe (``alpha_r >= 1``)."""

    name = "directive"

    def __init__(self, alpha_r: float = 4.0):
        if alpha_r < 1:
            raise ValueError("alpha_r must be >= 1")
        self.alpha_r = float(alpha_r)

    def shape(self, cos_s, cos_r, cos_b):
        return ((1.0 + cos_r) / 2.0) ** self.alpha_r * (cos_s > 0)

    def __repr__(self):
        return f"DirectivePattern(alpha_r={self.alpha_r:g})"


class BackscatteringPattern(ScatteringPattern):
    """Specular lobe (``alpha_r``, weight ``lambda_``) plus a lobe back towards
    the source (``alpha_i``, weight ``1 - lambda_``)."""

    name = "backscattering"

    def __init__(self, alpha_r: float = 4.0, alpha_i: float = 4.0, lambda_: float = 0.75):
        if alpha_r < 1 or alpha_i < 1:
            raise ValueError("alpha_r and alpha_i must be >= 1")
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError("lambda_ must be in [0, 1]")
        self.alpha_r, self.alpha_i, self.lambda_ = float(alpha_r), float(alpha_i), float(lambda_)

    def shape(self, cos_s, cos_r, cos_b):
        return (self.lambda_ * ((1.0 + cos_r) / 2.0) ** self.alpha_r
                + (1.0 - self.lambda_) * ((1.0 + cos_b) / 2.0) ** self.alpha_i) * (cos_s > 0)

    def __repr__(self):
        return (f"BackscatteringPattern(alpha_r={self.alpha_r:g}, alpha_i={self.alpha_i:g}, "
                f"lambda_={self.lambda_:g})")


def get_pattern(p) -> ScatteringPattern:
    """A pattern object from an instance or a name (``"lambertian"``,
    ``"directive"``, ``"backscattering"``, default parameters)."""
    if isinstance(p, ScatteringPattern):
        return p
    table = {"lambertian": LambertianPattern, "directive": DirectivePattern,
             "backscattering": BackscatteringPattern}
    if isinstance(p, str) and p.lower() in table:
        return table[p.lower()]()
    raise ValueError(f"unknown scattering pattern {p!r}")
