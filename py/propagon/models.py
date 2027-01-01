"""Channel models of your own, used by name everywhere in Propagon.

There are two kinds, for two situations.

**You have formulas or measured statistics.** Write a class with the parts that you know. A standard
model fills in the rest::

    import numpy as np
    from propagon import models

    @models.channel_model("Harbour", like="UMa", source="Measured in 2026", frequency_ghz=(3.3, 3.8))
    class Harbour:
        def line_of_sight(self, link):                    # probability, 0 to 1
            return np.exp(-link.distance_2d / 400)
        def path_loss(self, link):                        # dB, and the shadowing (standard deviation) in dB
            n = np.where(link.los, 21.0, 33.0)
            return 32.4 + n * np.log10(link.distance_3d) + 20 * np.log10(link.frequency_ghz), np.where(link.los, 3.0, 7.0)
        def parameters(self, link):                       # mean and standard deviation, as in TR 38.901 Table 7.5-6
            return dict(DS=(-7.2, 0.4)) if link.state == "LOS" else {}

``"Harbour"`` is then a scenario like ``"UMa"``: for :class:`~propagon.Simulation`, layouts, coverage maps
(``method="3gpp"``), the hybrid model, setup files, the network simulator
(``Network.hexagonal(scenario="Harbour")``) and the ready-made studies. All three methods are optional.

**You have a program that computes paths**, such as a ray tracer or a trained network. Write a function
that returns the paths of one link::

    @models.path_model("Two rays")
    def two_rays(tx, rx, fc, rng):
        ...
        return models.rays(gain_db, delay_s, departure, arrival, los=[True, False])

``models.tracer("Two rays")`` stands in for the ray tracer: in ``coverage_map(tracer=...)``, in
:func:`propagon.system.rt_link_budget` for network simulations, and in setup files (``model = "paths"``).

:func:`check` tries a model over distances, heights and frequencies and says what is wrong with it. Keep a
model in a file and load it with :func:`use`, or give the file to the command line with ``--models``.
A setup file can name a model but never loads or runs a program by itself.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import sys
import warnings
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace

import numpy as np

from .geometry import SPEED_OF_LIGHT
from .scenarios.tr38901 import LSP_NAMES, SCENARIOS, LinkParams, Scenario, get_scenario

__all__ = ["Link", "ModelError", "channel_model", "path_model", "rays", "Rays", "tracer", "PathTracer", "use", "names",
           "remove", "check", "Check", "TEMPLATE"]

#: Files with models that worker processes load too, separated like the entries of ``PATH``.
ENV = "PROPAGON_MODELS"
#: Installed packages can offer models: an entry point of this group names a module that defines them.
GROUP = "propagon.models"
METHODS = ("line_of_sight", "path_loss", "parameters")
_NUMBERS = tuple(f.name for f in fields(LinkParams) if f.name not in ("state", "mu", "sigma", "corr", "corr_dist", "extra"))

_CHANNEL: dict = {}             # name -> what @channel_model was given
_PATHS: dict = {}               # name -> what @path_model was given
_LOADED: dict = {}              # file -> names
_ENTRIES = [False]


class ModelError(ValueError):
    """A model of your own returns something that Propagon cannot use."""


@dataclass(frozen=True)
class Link:
    """What a model is asked about: one link, or arrays with many at once.

    Distances and heights in metres. ``distance_2d`` is the distance on the ground; in ``line_of_sight`` only its
    outdoor part counts, for users inside a building. ``los`` (True or False) is known in ``path_loss``, and
    ``state`` (``"LOS"``, ``"NLOS"`` or ``"O2I"`` for a user inside) in ``parameters``. New fields may come later;
    the ones here stay."""

    distance_2d: np.ndarray | float
    distance_3d: np.ndarray | float
    station_height: np.ndarray | float
    user_height: np.ndarray | float
    frequency_ghz: float | None = None
    los: np.ndarray | bool | None = None
    state: str | None = None


# --------------------------------------------------------------------------- #
# statistical models
# --------------------------------------------------------------------------- #
def _array(value, shape, name, what):
    try:
        return np.broadcast_to(np.asarray(value, float), shape)
    except (TypeError, ValueError):
        raise ModelError(f"{name}: {what} must return one number per link (shape {shape}), "
                         f"not {type(value).__name__} of shape {np.shape(value)}") from None


class _Own:
    """The methods of a scenario that ask a model of the user first."""

    def __repr__(self):
        return f"<Scenario {self.name}>"

    def __reduce__(self):                       # the class is made at run time: rebuild it from its name
        return _build, (self.name,), {k: v for k, v in self.__dict__.items() if k != "_own"}

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        fn = getattr(self._own, "line_of_sight", None)
        if fn is None:
            return super().los_probability(d2d_out, h_ut, h_bs)
        h = self.h_bs_default if h_bs is None else h_bs
        d, u, b = np.broadcast_arrays(*(np.asarray(v, float) for v in (d2d_out, h_ut, h)))
        p = _array(fn(Link(d[()], np.hypot(d, b - u)[()], b[()], u[()])), d.shape, self.name, "line_of_sight")
        if not np.all((p >= -1e-9) & (p <= 1 + 1e-9)):
            raise ModelError(f"{self.name}: line_of_sight must return probabilities from 0 to 1")
        return np.clip(p, 0.0, 1.0)[()]

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        lo, hi = self._range
        if not lo <= fc <= hi:
            from .simulation import ExtrapolationWarning
            warnings.warn(f"{self.name} is given for {lo:g} to {hi:g} GHz; {fc:g} GHz is extrapolated", ExtrapolationWarning, stacklevel=3)
        fn = getattr(self._own, "path_loss", None)
        if fn is None:
            return super().pathloss(d2d, d3d, h_bs, h_ut, fc, los, u_env=u_env)
        a = np.broadcast_arrays(*(np.asarray(v, float) for v in (d2d, d3d, h_bs, h_ut)), np.asarray(los, bool))
        out = fn(Link(*(v[()] for v in a[:4]), float(fc), a[4][()]))
        pl, sf = out if isinstance(out, tuple) and len(out) == 2 else (out, None)
        pl = _array(pl, a[0].shape, self.name, "path_loss")
        if np.isnan(pl).any():
            raise ModelError(f"{self.name}: path_loss returns values that are not a number")
        if sf is None:                          # only the loss: the shadowing of the standard model
            sf = super().pathloss(*a[:4], fc, a[4], u_env=u_env)[1]
        sf = _array(sf, a[0].shape, self.name, "the shadowing of path_loss")
        if not np.all(sf >= 0):
            raise ModelError(f"{self.name}: the shadowing of path_loss must be 0 dB or more")
        return pl[()], sf[()]

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        p = super().params(state, fc, d2d, h_ut, h_bs)
        fn = getattr(self._own, "parameters", None)
        if fn is None:
            return p
        new = fn(Link(float(d2d), math.hypot(d2d, h_bs - h_ut), float(h_bs), float(h_ut), float(fc), state == "LOS", state))
        return _merge(self.name, p, new or {})


def _merge(name, p: LinkParams, new) -> LinkParams:
    """The parameters ``p`` of the standard model with those of ``new`` in their place."""
    if not isinstance(new, dict):
        raise ModelError(f"{name}: parameters must return a dict, not {type(new).__name__}")
    mu, sigma, corr, dist, other = dict(p.mu), dict(p.sigma), np.array(p.corr, float), dict(p.corr_dist), {}
    for k, v in new.items():
        if k == "SF":
            raise ModelError(f"{name}: the shadowing SF comes from path_loss, not from parameters")
        if k in LSP_NAMES or k == "XPR":
            try:
                m, s = (float(q) for q in v)
            except (TypeError, ValueError):
                raise ModelError(f"{name}: {k} needs a mean and a standard deviation, such as ({-7.2 if k == 'DS' else 9}, 0.4)") from None
            if math.isnan(m) or not 0 <= s < math.inf:
                raise ModelError(f"{name}: {k} = ({m:g}, {s:g}) is not a mean and a standard deviation")
            if k == "XPR":
                other.update(xpr_mu=m, xpr_sigma=s)
            else:
                mu[k], sigma[k] = m, s
        elif k == "correlations":
            for pair, c in v.items():
                q = [LSP_NAMES.index(n) for n in str(pair).split("_") if n in LSP_NAMES]
                if len(q) != 2 or q[0] == q[1] or not -1 <= c <= 1:
                    raise ModelError(f"{name}: correlations need two of {', '.join(LSP_NAMES)} and a value from -1 to 1, such as DS_ASA = 0.6")
                corr[q[0], q[1]] = corr[q[1], q[0]] = float(c)
        elif k == "correlation_distances":
            bad = [n for n, m in v.items() if n not in LSP_NAMES or not m > 0]
            if bad:
                raise ModelError(f"{name}: correlation_distances need names of {', '.join(LSP_NAMES)} and metres above 0, not {bad[0]}")
            dist.update({n: float(m) for n, m in v.items()})
        elif k in _NUMBERS:
            if not np.isfinite(v) or (k in ("n_clusters", "n_rays") and (int(v) != v or v < (k == "n_rays"))):
                raise ModelError(f"{name}: {k} = {v!r} is not possible")
            other[k] = int(v) if k in ("n_clusters", "n_rays") else float(v)
        else:
            raise ModelError(f"{name}: parameters does not know {k!r}. Use {', '.join(n for n in LSP_NAMES if n != 'SF')}, XPR, "
                             f"correlations, correlation_distances, {', '.join(_NUMBERS)}")
    return replace(p, mu=mu, sigma=sigma, corr=corr, corr_dist=dist, **other)


def _build(name) -> Scenario:
    """The scenario object of a model of your own."""
    if name not in _CHANNEL:
        _load_outside()
    e = _CHANNEL[name]
    if e["scenario"] is not None:               # a Scenario of the user's own, complete in itself
        return e["scenario"]()
    base = copy.copy(get_scenario(e["like"]))
    space = {}
    if hasattr(e["model"], "path_loss") and hasattr(base, "pathloss_xy"):
        def hidden(self):                       # the street-grid law of the standard model gives way
            raise AttributeError("pathloss_xy")
        space["pathloss_xy"] = property(hidden)
    out = object.__new__(type("OwnScenario", (_Own, type(base)), space))
    out.__dict__.update(base.__dict__)
    out.__dict__.update(name=name, table_name=getattr(base, "table_name", None) or base.name, source=e["source"], _own=e["model"],
                        _range=e["frequency_ghz"])
    for key, v in (("h_bs_default", e["station_height"]), ("los_corr_dist", e["los_correlation_m"]), ("indoor", e["indoor"])):
        if v is not None:
            out.__dict__[key] = v
    return out


def _taken(name) -> bool:
    """A name of Propagon itself, which a model of your own cannot take."""
    from .scenarios import generic
    from .system.budget import SYSTEM_SCENARIOS
    return name in generic.UTILITY or name in generic.list_families() or name in generic.list_tables() or name in SYSTEM_SCENARIOS or \
        (name in SCENARIOS and name not in _CHANNEL)


def _name(name) -> str:
    if not isinstance(name, str) or not name.strip() or name != name.strip() or name.lower().endswith((".json", ".conf")) or \
            any(c in name for c in "/\\:<>\"'\n"):
        raise ModelError(f"{name!r} cannot be the name of a model: use words without / \\ : < > or quotes")
    return name


def channel_model(name: str, like="UMa", source: str = "", frequency_ghz=(0.5, 100.0), station_height: float | None = None,
                  indoor: bool | None = None, los_correlation_m: float | None = None):
    """Class decorator (or a function called with an object) that makes a model a scenario with the name ``name``.

    The class can have three methods, each with a :class:`Link` as its argument. The model ``like``, any scenario of
    Propagon, answers for the methods it does not have.

    * ``line_of_sight(link)`` returns the probability of line of sight.
    * ``path_loss(link)`` returns the loss in dB, or a tuple of the loss and the standard deviation of the shadowing in
      dB. For users inside a building it is the loss outside; the walls are added afterwards.
    * ``parameters(link)`` returns a dict with what differs from ``like`` in ``link.state``. ``DS``, ``ASD``, ``ASA``,
      ``ZSD`` and ``ZSA`` are ``(mean, standard deviation)`` of the base-10 logarithm, in seconds and in degrees. ``K``
      and ``XPR`` are the same in dB. ``n_clusters``, ``n_rays``, ``r_tau``, ``zeta``, ``c_ds``, ``c_asd``, ``c_asa``,
      ``c_zsa`` and ``zod_offset`` are numbers as in :class:`~propagon.LinkParams`. ``correlations`` holds pairs such
      as ``{"DS_ASA": 0.6}`` and ``correlation_distances`` metres such as ``{"DS": 30}``.

    The first two get arrays with many links at once: compute with NumPy and use ``np.where(link.los, a, b)``, not ``if``.

    ``frequency_ghz`` is the range the model is meant for; outside, Propagon warns. ``station_height`` (m), ``indoor`` and
    ``los_correlation_m`` replace those of ``like``. A subclass of :class:`~propagon.scenarios.Scenario` is complete in
    itself and can be registered too. The same name again replaces the earlier model."""
    _name(name)
    if _taken(name):
        raise ModelError(f"{name} is a scenario of Propagon. Give your model another name")
    lo, hi = (float(v) for v in frequency_ghz)
    if not 0 < lo < hi:
        raise ModelError(f"{name}: frequency_ghz needs a lower and an upper frequency")

    def add(model):
        cls = model if isinstance(model, type) else None
        if cls is not None and issubclass(cls, Scenario):
            entry = dict(scenario=cls, model=None)
        else:
            m = cls() if cls is not None else model
            have = [k for k in METHODS if callable(getattr(m, k, None))]
            if not have:
                raise ModelError(f"{name} needs at least one of the methods {', '.join(METHODS)}")
            entry = dict(scenario=None, model=m)
        old = _CHANNEL.get(name)
        _CHANNEL[name] = dict(entry, like=like, source=source, frequency_ghz=(lo, hi), station_height=station_height, indoor=indoor,
                              los_correlation_m=los_correlation_m)
        try:
            _build(name)
        except Exception:
            _CHANNEL.pop(name)
            if old:
                _CHANNEL[name] = old
            raise

        def factory():
            return _build(name)
        factory.source = source or "a model of your own"
        SCENARIOS[name] = factory
        return model
    return add


# --------------------------------------------------------------------------- #
# models that compute paths
# --------------------------------------------------------------------------- #
@dataclass
class Rays:
    """The paths of one link: see :func:`rays`."""

    a: np.ndarray                               # (n, 2, 2) without the random phases
    delay: np.ndarray
    departure: np.ndarray
    arrival: np.ndarray
    los: np.ndarray
    random_phase: bool = False


def _directions(v, n, what):
    v = np.atleast_2d(np.asarray(v, float))
    if v.shape == (n, 2):                       # azimuth and elevation in degrees
        az, el = np.radians(v).T
        return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    if v.shape != (n, 3):
        raise ModelError(f"{what} needs a direction for each of the {n} paths: (n, 3) vectors, or (n, 2) azimuth and elevation in degrees")
    r = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.all(np.isfinite(v)) or not np.all(r > 0):
        raise ModelError(f"{what} has a direction without a length")
    return v / r


def rays(gain_db, delay_s, departure, arrival, los=False, xpr_db=None, phase_deg=None, matrix=None) -> Rays:
    """The paths of one link, for a function with :func:`path_model` above it.

    Parameters
    ----------
    gain_db : power gain of each path between antennas without gain, in dB (a loss is negative). Without the phase that
        comes from the length of the path, which Propagon adds.
    delay_s : time from antenna to antenna in seconds, all of it and not only what is more than the first path.
    departure, arrival : directions, as vectors (n, 3) or as azimuth and elevation in degrees (n, 2). ``departure`` points
        away from the transmitter. ``arrival`` points from the receiver back to where the path comes from.
    los : which path is the line of sight. ``False`` for none.
    xpr_db : how much weaker the other polarization is, in dB. ``None``: nothing goes over to it.
    phase_deg : phase of each path. ``None``: random, but 0 for the line of sight.
    matrix : (n, 2, 2) complex field matrices, vertical and horizontal, instead of ``gain_db``, ``xpr_db`` and ``phase_deg``.

    No path at all is a valid answer: ``rays([], [], [], [])``."""
    tau = np.atleast_1d(np.asarray(delay_s, float))
    n = len(tau)
    if n == 0:
        return Rays(np.zeros((0, 2, 2), complex), tau, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, bool))
    try:
        direct = np.broadcast_to(np.asarray(los, bool), (n,)).copy()
        if matrix is None:
            g = 10 ** (np.broadcast_to(np.asarray(gain_db, float), (n,)) / 20)
            x = np.zeros(n) if xpr_db is None else np.where(direct, 0.0, 10 ** (-np.broadcast_to(np.asarray(xpr_db, float), (n,)) / 20))
            ph = 1.0 if phase_deg is None else np.exp(1j * np.radians(np.broadcast_to(np.asarray(phase_deg, float), (n,))))
            a = np.zeros((n, 2, 2), complex)
            a[:, 0, 0], a[:, 1, 1], a[:, 0, 1], a[:, 1, 0] = g * ph, -g * ph, g * x * ph, g * x * ph
        else:
            a = np.asarray(matrix, complex).reshape(n, 2, 2)
    except ValueError:
        raise ModelError(f"rays: {n} delays, but another number of gains, phases or matrices") from None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(tau))):
        raise ModelError("rays: a gain or a delay is not a finite number")
    if np.any(tau < 0):
        raise ModelError("rays: a delay is negative")
    return Rays(a, tau, _directions(departure, n, "departure"), _directions(arrival, n, "arrival"), direct, matrix is None and phase_deg is None)


def path_model(name: str, source: str = "", frequency_ghz=(0.1, 1000.0)):
    """Decorator for a function that computes the paths of one link.

    The function gets ``tx`` and ``rx`` (positions in metres, 3 numbers each), ``fc`` (Hz) and ``rng`` (a NumPy random
    generator that is the same whenever the same link is asked for with the same seed), and returns :func:`rays`.
    :func:`tracer` then makes it a stand-in for the ray tracer."""
    _name(name)
    lo, hi = (float(v) for v in frequency_ghz)

    def add(fn: Callable):
        if not callable(fn):
            raise ModelError(f"{name}: path_model goes above a function")
        _PATHS[name] = dict(function=fn, source=source, frequency_ghz=(lo, hi))
        return fn
    return add


@dataclass
class PathTracer:
    """A :func:`path_model` with the methods of :class:`~propagon.raytrace.RayTracer` that the simulators call."""

    name: str
    seed: int = 0
    scene: object = None                        # a map that the coverage map draws; the model itself does not see it
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.name not in _PATHS:
            _load_outside()
        if self.name not in _PATHS:
            raise ModelError(f"unknown path model {self.name!r}" + (f"; choose from {sorted(_PATHS)}" if _PATHS else
                             ". Load the file it is in with propagon.models.use, or with --models on the command line"))

    def _one(self, tx, rx, fc) -> Rays:
        e = _PATHS[self.name]
        key = zlib.crc32(np.round(np.r_[tx, rx, fc / 1e6], 6).tobytes())
        rng = np.random.default_rng([int(self.seed), key])
        out = e["function"](tx.copy(), rx.copy(), float(fc), rng)
        if not isinstance(out, Rays):
            raise ModelError(f"{self.name} must return propagon.models.rays(...), not {type(out).__name__}")
        if out.random_phase and len(out.delay):
            rng = np.random.default_rng([int(self.seed), key, 1])       # the function may have used any number of draws
            ph = np.exp(2j * np.pi * rng.random((len(out.delay), 2, 2)))
            ph[out.los] = 1.0
            out = replace(out, a=out.a * ph)
        return out

    def trace(self, tx, rx, fc: float, tx_velocity=None, rx_velocity=None):
        """The paths from ``tx`` to every receiver ``rx`` (N, 3) as :class:`~propagon.raytrace.Paths`."""
        from .interop.base import build_paths
        lo, hi = _PATHS[self.name]["frequency_ghz"]
        if not lo <= fc / 1e9 <= hi:
            from .simulation import ExtrapolationWarning
            warnings.warn(f"{self.name} is given for {lo:g} to {hi:g} GHz; {fc / 1e9:g} GHz is extrapolated", ExtrapolationWarning, stacklevel=2)
        tx, rx = np.asarray(tx, float).reshape(3), np.atleast_2d(np.asarray(rx, float))
        vt = np.zeros(3) if tx_velocity is None else np.asarray(tx_velocity, float).reshape(3)
        vr = np.broadcast_to(np.zeros(3) if rx_velocity is None else np.asarray(rx_velocity, float), rx.shape)
        r = [self._one(tx, q, fc) for q in rx]
        i = np.repeat(np.arange(len(rx)), [len(q.delay) for q in r])
        cat = lambda k: np.concatenate([getattr(q, k) for q in r])
        dod, doa, los = cat("departure"), cat("arrival"), cat("los")
        doppler = (dod @ vt + (doa * vr[i]).sum(1)) * fc / SPEED_OF_LIGHT
        code = np.where(los, 0, 1)[:, None]                             # anything but the line of sight counts as a reflection
        return build_paths(tx, rx, fc, i, cat("a"), cat("delay"), dod, doa, np.full((len(i), 1, 3), np.nan), code, doppler=doppler,
                           tx_velocity=vt, rx_velocity=vr.copy(), info=dict(model=self.name, **self.info))

    def trace_many(self, txs, rx, fc: float, tx_velocity=None, rx_velocity=None) -> list:
        """:meth:`trace` from each transmitter of ``txs`` (M, 3)."""
        txs = np.atleast_2d(np.asarray(txs, float))
        rxs = list(rx) if isinstance(rx, (list, tuple)) else [rx] * len(txs)
        vr = list(rx_velocity) if isinstance(rx_velocity, (list, tuple)) else [rx_velocity] * len(txs)
        vt = [None] * len(txs) if tx_velocity is None else np.broadcast_to(np.asarray(tx_velocity, float), txs.shape)
        return [self.trace(t, q, fc, a, b) for t, q, a, b in zip(txs, rxs, vt, vr)]


def tracer(name: str, seed: int = 0, scene=None) -> PathTracer:
    """A path model as a stand-in for the ray tracer. ``scene`` lets a coverage map leave out the buildings."""
    return PathTracer(name, seed, scene)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _run_file(path) -> list:
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    if path in _LOADED:
        return _LOADED[path]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"there is no file {path}")
    if not path.lower().endswith(".py"):
        raise ModelError(f"{path} is not a Python file (.py)")
    before = (dict(_CHANNEL), dict(_PATHS))
    mod = f"propagon_own_models_{zlib.crc32(path.encode()):08x}"
    spec = importlib.util.spec_from_file_location(mod, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(mod, None)
        raise
    new = [n for now, old in zip((_CHANNEL, _PATHS), before) for n in now if now[n] is not old.get(n)]
    if not new:
        raise ModelError(f"{path} defines no model. Put @models.channel_model(...) above a class or @models.path_model(...) above a function")
    _LOADED[path] = new
    return new


def use(path) -> list:
    """Run a Python file with models and return their names. Programs that Propagon starts for simulations side by side
    load it too. Only use files that you trust: a model is a program."""
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    new = _run_file(path)
    have = [p for p in os.environ.get(ENV, "").split(os.pathsep) if p]
    if path not in have:
        os.environ[ENV] = os.pathsep.join([*have, path])
    return list(new)


def _load_outside():
    """The files named in the environment (by :func:`use` in the parent process, or by the user) and installed packages."""
    for p in os.environ.get(ENV, "").split(os.pathsep):
        if p:
            _run_file(p)
    if not _ENTRIES[0]:
        _ENTRIES[0] = True
        from importlib.metadata import entry_points
        for e in entry_points(group=GROUP):
            try:
                e.load()
            except Exception as err:            # one broken package does not take the others along
                warnings.warn(f"the models of the package entry {e.name} could not be loaded: {err}", stacklevel=2)


def find(name) -> bool:
    """Whether ``name`` is a channel model of your own, looking in files and installed packages if needed."""
    if name not in _CHANNEL:
        _load_outside()
    return name in _CHANNEL


def names(kind: str | None = None) -> list:
    """The models of your own that are loaded: all, or only ``kind`` ``"channel"`` or ``"paths"``."""
    _load_outside()
    return sorted([*(_CHANNEL if kind != "paths" else ()), *(_PATHS if kind != "channel" else ())])


def remove(name: str):
    """Forget a model of your own."""
    if name not in _CHANNEL and name not in _PATHS:
        raise ModelError(f"there is no model {name!r} of your own")
    if _CHANNEL.pop(name, None) is not None:
        SCENARIOS.pop(name, None)
    _PATHS.pop(name, None)
    for p, n in list(_LOADED.items()):
        if name in n:
            del _LOADED[p]


# --------------------------------------------------------------------------- #
# checking
# --------------------------------------------------------------------------- #
@dataclass
class Check:
    """What :func:`check` found. ``errors`` stop a simulation or make it wrong, ``remarks`` may be intended."""

    name: str
    errors: list = field(default_factory=list)
    remarks: list = field(default_factory=list)
    done: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self):
        out = [f"{self.name}: " + ("ready to use" if self.ok else f"{len(self.errors)} problem{'s' if len(self.errors) > 1 else ''}")]
        out += [f"  problem: {e}" for e in self.errors] + [f"  please look at: {e}" for e in self.remarks] + [f"  checked: {e}" for e in self.done]
        return "\n".join(out)


def _free_space(d, f):
    return 32.45 + 20 * np.log10(np.maximum(d, 1.0)) + 20 * np.log10(f)


def check(name: str) -> Check:
    """Try a model over its frequencies, over distances from 10 m to 5 km and over user heights, then in a link and in a
    small network. Returns a :class:`Check`; ``check(...).ok`` tells whether the model can be used."""
    out = Check(name)
    if name not in _CHANNEL and name not in _PATHS:
        _load_outside()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name in _CHANNEL:
            _check_channel(name, out)
        elif name in _PATHS:
            _check_paths(name, out)
        else:
            raise ModelError(f"there is no model {name!r} of your own" + (f"; loaded are {names()}" if names() else ""))
    return out


def _attempt(out, what, fn):
    try:
        r = fn()
    except Exception as e:
        out.errors.append(f"{what}: {e if isinstance(e, ModelError) else type(e).__name__ + ': ' + str(e)}")
        return None
    return r


def _check_channel(name, out):
    sc = _build(name)
    lo, hi = _CHANNEL[name]["frequency_ghz"]
    fs = np.geomspace(max(lo, 0.5), min(hi, 100.0), 3)
    d = np.geomspace(10, 150 if sc.indoor else 5000, 60)
    hb = float(sc.h_bs_default)
    grid_d, grid_h = np.meshgrid(d, [1.5] if sc.indoor else [1.5, 10.0], indexing="ij")
    d3 = np.hypot(grid_d, hb - grid_h)
    p = _attempt(out, "line_of_sight", lambda: np.asarray(sc.los_probability(grid_d, grid_h, hb), float))
    if p is not None:
        one = _attempt(out, "line_of_sight for a single link", lambda: [float(sc.los_probability(float(a), 1.5, hb)) for a in d[::20]])
        if one is not None and not np.allclose(one, p[::20, 0], atol=1e-6):
            out.errors.append("line_of_sight gives other values for many links at once than for each link alone")
        if p[0, 0] < p[-1, 0] - 0.05:
            out.remarks.append(f"line of sight is more likely at {d[-1]:.0f} m ({p[-1, 0]:.2f}) than at 10 m ({p[0, 0]:.2f})")
    for f in fs:
        for los in (True, False):
            st = "with" if los else "without"
            r = _attempt(out, f"path_loss at {f:.3g} GHz {st} line of sight", lambda f=f, los=los: sc.pathloss(grid_d, d3, hb, grid_h, f, np.full(grid_d.shape, los)))
            if r is None:
                return
            pl = np.asarray(r[0], float)
            one = _attempt(out, "path_loss for a single link", lambda f=f, los=los: [float(sc.pathloss(float(a), float(b), hb, 1.5, f, los)[0]) for a, b in zip(d[::20], d3[::20, 0])])
            if one is not None and not np.allclose(one, pl[::20, 0], atol=1e-6):
                out.errors.append(f"path_loss at {f:.3g} GHz gives other values for many links at once than for each link alone")
            if np.any(np.diff(pl[:, 0]) < -1.0):
                k = int(np.argmin(np.diff(pl[:, 0])))
                out.remarks.append(f"at {f:.3g} GHz {st} line of sight, the loss falls by {-np.diff(pl[:, 0])[k]:.1f} dB from {d[k]:.0f} to {d[k + 1]:.0f} m")
            gap = _free_space(d3, f) - pl
            if gap.max() > 6:
                i = np.unravel_index(np.argmax(gap), gap.shape)
                out.remarks.append(f"at {f:.3g} GHz and {grid_d[i]:.0f} m {st} line of sight, the loss is {gap.max():.0f} dB less than in free space")
    mixed = np.arange(grid_d.size).reshape(grid_d.shape) % 2 == 0
    a, b, c = (np.asarray(sc.pathloss(grid_d, d3, hb, grid_h, fs[1], q)[0], float) for q in (mixed, np.ones_like(mixed), np.zeros_like(mixed)))
    if not np.allclose(a, np.where(mixed, b, c), atol=1e-6):
        out.errors.append("path_loss is wrong when only some of the links have line of sight. Use np.where(link.los, a, b), not if")
    out.done.append(f"{'line of sight, ' if p is not None else ''}path loss and shadowing at {', '.join(f'{f:.3g}' for f in fs)} GHz from 10 to {d[-1]:.0f} m")
    for state in ("LOS", "NLOS") if sc.indoor else ("LOS", "NLOS", "O2I"):
        for f in fs:
            q = _attempt(out, f"parameters for {state} at {f:.3g} GHz", lambda state=state, f=f: sc.params(state, f, 100.0, 1.5, hb))
            if q is None:
                break
            if np.linalg.eigvalsh(q.corr).min() < -1e-6:
                out.remarks.append(f"the correlations for {state} contradict each other. Propagon takes the nearest ones that do not")
                break
            if q.mu["DS"] > -4:
                out.errors.append(f"the delay spread for {state} is {10 ** q.mu['DS']:.3g} s. DS is the base-10 logarithm of seconds, such as -7 for 100 ns")
                break
            if max(q.mu[k] for k in ("ASD", "ASA", "ZSD", "ZSA")) > 2.3:
                out.errors.append(f"an angle spread for {state} is above 200 degrees. Give the base-10 logarithm of degrees, such as 1.5 for 32 degrees")
                break
    if out.errors:
        return
    out.done.append("spreads, clusters and correlations of every state")
    fc = float(fs[1]) * 1e9

    def link():
        from .layout import Receiver, Transmitter
        from .simulation import Simulation
        tx, rx = Transmitter(position=np.array([0.0, 0.0, hb])), Receiver(position=np.array([40.0, 20.0, 1.5]))
        c = [Simulation(name, fc=fc, seed=1).run(tx, rx).coeff for _ in range(2)]
        if not np.all(np.isfinite(c[0])):
            raise ModelError("the channel holds values that are not finite")
        if not np.array_equal(c[0], c[1]):
            raise ModelError("the same seed gives different channels. Take no random numbers inside the model")
        return True

    def network():
        from .system import Network, link_budget
        net = Network.hexagonal(isd=60 if sc.indoor else 400, n_rings=1, sectors=3, h_bs=hb, scenario=name, fc=fc, bandwidth=20e6)
        lb = link_budget(net, net.drop_ues(per_cell=3, seed=1), seed=1)
        if not np.all(np.isfinite(lb.coupling_db)):
            raise ModelError("a link of the network has no finite loss")
        return True
    if _attempt(out, "a link", link):
        out.done.append("a link, twice with the same result")
    if _attempt(out, "a network", network):
        out.done.append("a network of 21 cells")


def _check_paths(name, out):
    lo, hi = _PATHS[name]["frequency_ghz"]
    t, tx = PathTracer(name, 1), np.array([0.0, 0.0, 10.0])
    d = np.geomspace(10, 1000, 12)
    a = np.linspace(0, 5, 12)
    rx = np.c_[d * np.cos(a), d * np.sin(a), np.full(12, 1.5)]
    for f in np.geomspace(max(lo, 0.5), min(hi, 100.0), 3):
        p = _attempt(out, f"paths at {f:.3g} GHz", lambda f=f: t.trace(tx, rx, f * 1e9))
        if p is None:
            return
        if not p.valid.any():
            out.remarks.append(f"no link of 10 to 1000 m has a path at {f:.3g} GHz")
            continue
        r = np.linalg.norm(rx - tx, axis=1)
        early = p.valid & (p.delay * SPEED_OF_LIGHT < 0.999 * r[:, None] - 1e-3)
        if early.any():
            i, k = np.argwhere(early)[0]
            out.errors.append(f"a path arrives after {p.delay[i, k] * 1e9:.4g} ns over {r[i]:.0f} m, faster than light. Delays count from the transmitter, not from the first path")
            return
        sees = p.valid & (p.kind == 0)
        if np.any(sees):
            i, k = np.nonzero(sees)
            u = (rx - tx)[i] / r[i, None]
            if np.any((p.dod[i, k] * u).sum(1) < 0.99) or np.any((p.doa[i, k] * -u).sum(1) < 0.99):
                out.errors.append("the line of sight points another way than from antenna to antenna. The direction of arrival points from the receiver back to the transmitter")
                return
        g = p.gain_db() + _free_space(r, f)
        if np.nanmax(g) > 6:
            out.remarks.append(f"at {f:.3g} GHz a link is {np.nanmax(g):.0f} dB stronger than in free space")
        q = t.trace(tx, rx[::-1], f * 1e9)
        if not np.allclose(q.gain_db()[::-1], p.gain_db(), equal_nan=True):
            out.errors.append("the same link gives different paths when it is asked for again. Take random numbers only from rng")
            return
    out.done.append("directions, delays and gains of links from 10 to 1000 m")

    def network():
        from .system import Network, rt_link_budget, rt_users
        from .coverage import Site
        s = [[0.0, 0.0, 10.0], [200.0, 0.0, 10.0]]
        net = Network.from_sites([Site(q) for q in s], fc=float(np.sqrt(max(lo, 0.5) * min(hi, 100.0))) * 1e9, bandwidth=20e6)
        lb = rt_link_budget(net, rt_users(n=8, area=((20, 180), (-60, 60)), seed=1, min_distance_to=s), tracer=t)
        return bool(np.all(np.isfinite(lb.coupling_db)))
    if _attempt(out, "a network", network):
        out.done.append("a network of two sites")


#: The file that ``propagon model new`` writes.
TEMPLATE = '''"""A channel model of my own for Propagon. Change it, then run: propagon model check {file}"""
import numpy as np

from propagon import models


@models.channel_model("{name}", like="UMa", source="where the numbers come from", frequency_ghz=(0.5, 6))
class Model:
    """The model "like" answers for every method that you delete here."""

    def line_of_sight(self, link):
        """Probability of line of sight, 0 to 1."""
        return np.exp(-link.distance_2d / 200)

    def path_loss(self, link):
        """Loss in dB and the standard deviation of the shadowing in dB."""
        f, d = link.frequency_ghz, np.maximum(link.distance_3d, 1.0)
        seen = 32.4 + 21 * np.log10(d) + 20 * np.log10(f)
        hidden = 22.4 + 35.3 * np.log10(d) + 21.3 * np.log10(f)
        return np.where(link.los, seen, np.maximum(seen, hidden)), np.where(link.los, 4.0, 7.8)

    def parameters(self, link):
        """What differs from "like": mean and standard deviation. DS is lg(seconds), angles are lg(degrees), K is in dB."""
        if link.state == "LOS":
            return dict(DS=(-7.1, 0.4), K=(9.0, 3.5))
        return dict(DS=(-6.7, 0.4), n_clusters=20)
'''


def add_parser(sub):
    """Add the ``model`` command to the argparse sub-parsers ``sub``."""
    c = sub.add_parser("model", help="channel models of your own: new, check, list").add_subparsers(dest="action", required=True)
    p = c.add_parser("new", help="write a file with a model to change")
    p.add_argument("name")
    p.add_argument("--out", help="file to write (default: the name in small letters, .py)")
    p.add_argument("--force", action="store_true", help="replace a file that is there already")
    p = c.add_parser("check", help="try the models of a file and say what is wrong")
    p.add_argument("file")
    c.add_parser("list", help="the models of installed packages and of the files in " + ENV)


def run_command(a) -> int:
    """Run the parsed ``model`` command; returns the exit code."""
    try:
        if a.action == "new":
            _name(a.name)
            if _taken(a.name):
                raise ModelError(f"{a.name} is a scenario of Propagon. Give your model another name")
            path = a.out or "".join(c if c.isalnum() else "_" for c in a.name.lower()) + ".py"
            if os.path.exists(path) and not a.force:
                print(f"{path} is there already. Add --force to replace it.", file=sys.stderr)
                return 1
            with open(path, "w", encoding="utf-8") as f:
                f.write(TEMPLATE.replace("{name}", a.name).replace("{file}", os.path.basename(path)))
            print(f"written to {path}. Change it, then run: propagon model check {path}")
        elif a.action == "check":
            found = [check(n) for n in use(a.file)]
            print("\n\n".join(str(r) for r in found))
            return 0 if all(r.ok for r in found) else 1
        else:
            have = names()
            print("\n".join(have) if have else "no models of your own. Write one with: propagon model new NAME")
    except (ModelError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0
