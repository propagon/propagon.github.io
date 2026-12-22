"""Plots of antennas, tracks, layouts, scenes, scatterers, random fields and orbits.

Every function draws into a Matplotlib axes (``ax``; a new figure when omitted) and returns
it, so plots can be combined, styled and saved with the usual Matplotlib calls::

    ax = propagon.plotting.plot_layout(layout)
    ax.figure.savefig("layout.png")

Matplotlib is an optional dependency (``pip install "propagon[plot]"``) and is imported only
when a plot is made. :func:`mrt_pattern` needs only NumPy; :func:`beam_explorer` steers its
beam to the mouse pointer in an interactive window.
"""
from __future__ import annotations

import numpy as np

from .geometry import SPEED_OF_LIGHT

__all__ = ["mrt_pattern", "beam_explorer", "plot_pattern", "plot_track", "plot_layout", "plot_scene",
           "plot_clusters", "plot_map", "plot_acf", "plot_orbit", "plot_ground_track", "plot_earth"]

BLUE, ORANGE, GREEN, GREY = "#338ced", "#e76624", "#13a688", "#8a8f98"


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError('plots need Matplotlib: pip install "propagon[plot]"') from e
    return plt


def _axes(ax, three_d=False):
    if ax is not None:
        return ax
    return _plt().figure().add_subplot(projection="3d" if three_d else None)


def _colorbar(ax, artist, label):
    ax.figure.colorbar(artist, ax=ax, label=label, shrink=0.8)


def _equal_3d(ax, P):
    P = np.asarray(P, float).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    span = np.maximum(np.ptp(P, axis=0), 1e-3 * max(np.ptp(P, axis=0).max(), 1.0))
    ax.set_box_aspect(np.maximum(span / span.max(), 0.15))
    ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")


# --------------------------------------------------------------------------- #
# antennas
# --------------------------------------------------------------------------- #

def _field(array, az, el, fc):
    """Element fields including the position phase towards ``az``, ``el`` in degrees."""
    a = array if fc is None else array.with_fc(fc)
    f = fc or getattr(a, "fc", None)
    if f is None:
        raise ValueError("give the carrier frequency fc: the array has none")
    az, el = np.deg2rad(az), np.deg2rad(el)
    ft, fp = a.field_local(np.pi / 2 - el, az)
    u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    ph = np.exp(2j * np.pi * f / SPEED_OF_LIGHT * u @ np.asarray(a.element_positions()).T)
    return ft * ph, fp * ph


def mrt_pattern(array, azimuth: float, elevation: float, az=None, el=None, fc: float | None = None,
                jones=(1.0, 0.0)) -> np.ndarray:
    """Power radiated by ``array`` when maximum-ratio transmission points it at
    ``azimuth``, ``elevation`` (degrees, local coordinates of the array).

    ``jones`` is the (vertical, horizontal) polarization of the probe at the target. Returns the
    linear directive gain on the grid ``el`` x ``az`` in degrees (default: 2 degrees), with
    unit transmit power shared by the elements."""
    az = np.arange(-180.0, 181.0, 2.0) if az is None else np.asarray(az, float)
    el = np.arange(-90.0, 91.0, 2.0) if el is None else np.asarray(el, float)
    t, p = _field(array, np.float64(azimuth), np.float64(elevation), fc)
    j = np.asarray(jones, complex) / np.linalg.norm(jones)
    w = np.conj(j[0] * t + j[1] * p)
    if not np.any(np.abs(w) > 0):
        raise ValueError("the array radiates nothing towards the target in this polarization")
    w = w / np.linalg.norm(w)
    A, E = np.meshgrid(az, el)
    ft, fp = _field(array, A, E, fc)
    return np.abs(ft @ w) ** 2 + np.abs(fp @ w) ** 2


def beam_explorer(array, fc: float | None = None, jones=(1.0, 0.0), start=(0.0, 0.0), res_deg: float = 2.0,
                  ax=None):
    """Beam of ``array`` steered to the mouse pointer (maximum-ratio transmission).

    The image shows the radiated power relative to its maximum; the circle marks the target. A click
    freezes the beam and another click releases it. Without an interactive window
    the beam stays at ``start``. ``ax.steer(azimuth, elevation)`` moves it from code."""
    ax = _axes(ax)
    az, el = np.arange(-180, 180 + res_deg, res_deg), np.arange(-90, 90 + res_deg, res_deg)

    def db(a, e):
        g = mrt_pattern(array, a, e, az, el, fc, jones)
        return 10 * np.log10(np.maximum(g / g.max(), 1e-4))
    im = ax.imshow(db(*start), origin="lower", extent=(-180, 180, -90, 90), vmin=-30, vmax=0,
                   cmap="viridis", aspect="auto")
    mark, = ax.plot(*[[v] for v in start], "o", mfc="none", mec="white", ms=12)
    _colorbar(ax, im, "relative power [dB]")
    ax.set(xlabel="azimuth [deg]", ylabel="elevation [deg]", title="Beam towards the marked direction")
    state = {"frozen": False}

    def steer(a, e):
        im.set_data(db(a, e))
        mark.set_data([a], [e])
        ax.figure.canvas.draw_idle()

    def move(ev):
        if ev.inaxes is ax and not state["frozen"]:
            steer(ev.xdata, ev.ydata)

    def click(ev):
        if ev.inaxes is ax:
            state["frozen"] = not state["frozen"]
    ax.steer = steer
    ax.figure.canvas.mpl_connect("motion_notify_event", move)
    ax.figure.canvas.mpl_connect("button_press_event", click)
    return ax


def plot_pattern(array, element: int = 0, kind: str = "3d", dynamic_range_db: float = 30.0,
                 fc: float | None = None, res_deg: float = 3.0, ax=None):
    """Directive gain of one element of ``array`` in dBi.

    ``kind="3d"`` draws the gain as distance from the centre, ``"map"`` as an azimuth-elevation
    image and ``"cuts"`` as the two principal cuts through the direction of the maximum."""
    if kind not in ("3d", "map", "cuts"):
        raise ValueError("kind must be '3d', 'map' or 'cuts'")
    az, el = np.arange(-180, 180 + res_deg, res_deg), np.arange(-90, 90 + res_deg, res_deg)
    a = array if fc is None else array.with_fc(fc)
    A, E = np.meshgrid(np.deg2rad(az), np.deg2rad(el))
    ft, fp = a.field_local(np.pi / 2 - E, A)
    g = 10 * np.log10(np.maximum(np.abs(ft[..., element]) ** 2 + np.abs(fp[..., element]) ** 2, 1e-20))
    top = float(g.max())
    if kind == "3d":
        ax = _axes(ax, True)
        plt = _plt()
        r = np.clip(g - top + dynamic_range_db, 0, None)
        col = plt.cm.viridis(r / dynamic_range_db)
        ax.plot_surface(r * np.cos(E) * np.cos(A), r * np.cos(E) * np.sin(A), r * np.sin(E),
                        facecolors=col, rstride=1, cstride=1, linewidth=0, antialiased=False)
        m = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(top - dynamic_range_db, top))
        _colorbar(ax, m, "gain [dBi]")
        lim = (-dynamic_range_db, dynamic_range_db)
        ax.set(xlim=lim, ylim=lim, zlim=lim, xlabel="x", ylabel="y", zlabel="z", xticks=[], yticks=[],
               zticks=[])
        ax.set_box_aspect((1, 1, 1))
        return ax
    ax = _axes(ax)
    if kind == "map":
        im = ax.pcolormesh(az, el, g, cmap="viridis", vmin=top - dynamic_range_db, vmax=top,
                           shading="nearest")
        _colorbar(ax, im, "gain [dBi]")
        ax.set(xlabel="azimuth [deg]", ylabel="elevation [deg]")
        return ax
    ie, ia = np.unravel_index(np.argmax(g), g.shape)
    ax.plot(az, g[ie], color=BLUE, lw=2, label=f"azimuth cut at {el[ie]:.0f}° elevation")
    ax.plot(el, g[:, ia], color=ORANGE, lw=2, label=f"elevation cut at {az[ia]:.0f}° azimuth")
    ax.set(xlabel="angle [deg]", ylabel="gain [dBi]", ylim=(top - dynamic_range_db, top + 2),
           xlim=(-180, 180))
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


# --------------------------------------------------------------------------- #
# tracks, layouts, scenes
# --------------------------------------------------------------------------- #

def plot_track(track, ax=None, color=BLUE, label=None, orientation_every: int | None = None):
    """Top view of a track with its start and the starts of its segments.
    ``orientation_every`` draws the heading at every n-th snapshot."""
    ax = _axes(ax)
    P = track.positions
    ax.plot(P[:, 0], P[:, 1], color=color, lw=2, label=label)
    ax.plot(*P[0, :2], "o", color=color, ms=7)
    for i, s in enumerate(track.segments or []):
        q = P[s["index"]]
        ax.plot(*q[:2], "|", color=color, ms=12, mew=2)
        ax.annotate(s.get("state") or s.get("name") or str(i + 1), q[:2], xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    if orientation_every:
        k = np.arange(0, len(P), orientation_every)
        b = np.deg2rad(track.orientations[k, 0])
        ax.quiver(P[k, 0], P[k, 1], np.cos(b), np.sin(b), color=color, width=0.003)
    ax.set(xlabel="x [m]", ylabel="y [m]")
    ax.set_aspect("equal", "datalim")
    return ax


def plot_layout(layout, names: bool = True, links: bool = False, sector_length: float | None = None, ax=None):
    """Top view of a :class:`~propagon.network.Layout`: transmitters with their boresight, receivers
    with their tracks and, with ``links``, a line for every paired link."""
    ax = _axes(ax)
    T = np.array([t.position for t in layout.tx], float).reshape(-1, 3)
    R = np.array([r.track.positions[0] for r in layout.rx], float).reshape(-1, 3)
    if links:
        for i, j in np.argwhere(layout.pairing):
            ax.plot(*zip(T[j, :2], R[i, :2]), color=GREY, lw=0.6, alpha=0.6, zorder=0)
    if sector_length is None:
        ext = np.ptp(np.vstack([T, R])[:, :2], axis=0).max() if len(T) + len(R) > 1 else 100.0
        sector_length = 0.05 * ext
    for t in layout.tx:
        b = np.deg2rad(t.orientation[0])
        ax.plot([t.position[0], t.position[0] + sector_length * np.cos(b)],
                [t.position[1], t.position[1] + sector_length * np.sin(b)], color=ORANGE, lw=1.5)
    ax.plot(T[:, 0], T[:, 1], "^", color=ORANGE, ms=9, label="transmitters")
    for r in layout.rx:
        if r.track.n_snapshots > 1:
            ax.plot(r.track.positions[:, 0], r.track.positions[:, 1], color=BLUE, lw=2)
    if len(R):
        ind = np.array([bool(r.indoor) for r in layout.rx])
        ax.plot(R[~ind, 0], R[~ind, 1], "o", color=BLUE, ms=6, label="receivers")
        if ind.any():
            ax.plot(R[ind, 0], R[ind, 1], "s", mfc="none", mec=BLUE, ms=6, label="indoor receivers")
    if names:
        seen = set()
        for d, p in [*zip(layout.tx, T), *zip(layout.rx, R)]:
            k = tuple(np.round(p[:2], 3))
            if k not in seen:              # one label for the sectors of a site
                seen.add(k)
                nm = d.name.rsplit("-", 1)[0] if any(d is t for t in layout.tx) else d.name
                ax.annotate(nm, p[:2], xytext=(6, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="x [m]", ylabel="y [m]")
    ax.set_aspect("equal", "datalim")
    ax.legend()
    return ax


def plot_scene(scene, ax=None, alpha: float = 0.9, max_triangles: int = 50000):
    """3-D view of a :class:`~propagon.scene.Scene` (or any mesh made into one), coloured by material."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = _axes(ax, True)
    tris, mats, _, _ = scene.triangles()
    if len(tris) > max_triangles:
        raise ValueError(f"{len(tris)} triangles are too many for Matplotlib; use propagon.show(scene) "
                         "or raise max_triangles")
    palette = [GREY, BLUE, ORANGE, GREEN, "#fbb315", "#c678dd"]
    used = np.unique(mats)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = 0.65 + 0.35 * np.abs(n @ np.array([0.4, 0.3, 0.87]))
    from matplotlib.colors import to_rgb
    base = np.array([to_rgb(palette[list(used).index(m) % len(palette)]) for m in mats])
    ax.add_collection3d(Poly3DCollection(tris, facecolors=np.c_[base * light[:, None],
                                                                np.full(len(tris), alpha)]))
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(min(lo[2], 0), hi[2] + 1e-3))
    _equal_3d(ax, [lo, hi])
    for i, m in enumerate(used[:len(palette)]):
        mat = scene.materials[int(m)]
        ax.plot([], [], "s", color=palette[i], label=getattr(mat, "name", str(mat)))
    ax.legend()
    return ax


def plot_clusters(channel, cluster: int | None = None, ax=None):
    """Scatterer positions of a channel in 3-D: the last bounce of every path, seen from the
    receiver, and the first bounce, seen from the transmitter.

    By default one mean position per cluster; ``cluster`` shows the single rays of one cluster."""
    info = channel.path_info
    if "scatterers" not in info:
        raise ValueError("this channel holds no scatterer positions")
    ax = _axes(ax, True)
    last, first = np.asarray(info["scatterers"], float), np.asarray(info["first_bounce"], float)
    cl = channel.clusters
    n = cl.aod.shape[0] if cl is not None else 1
    last, first = last.reshape(n, -1, 3), first.reshape(n, -1, 3)
    if cluster is not None:
        last, first = last[cluster], first[cluster]
    elif n > 1:
        last, first = last.mean(1), first.mean(1)
    last, first = last.reshape(-1, 3), first.reshape(-1, 3)
    tx = np.atleast_2d(channel.tx_position)[0]
    rx = channel.rx_positions
    for f, b in zip(first, last):
        ax.plot(*np.array([tx, f, b, rx[0]]).T, color=GREY, lw=0.5, alpha=0.5)
    ax.plot(*first.T, "o", color=ORANGE, ms=5, label="first bounce")
    ax.plot(*last.T, "o", color=GREEN, ms=5, label="last bounce")
    ax.plot(*tx, "^", color=ORANGE, ms=10, label="transmitter")
    ax.plot(*rx.T, "-", color=BLUE, lw=2)
    ax.plot(*rx[0], "s", color=BLUE, ms=8, label="receiver")
    _equal_3d(ax, np.vstack([first, last, tx, rx]))
    ax.legend()
    return ax


# --------------------------------------------------------------------------- #
# maps and random fields
# --------------------------------------------------------------------------- #

def plot_map(x, y, values, label: str = "", ax=None, vmin=None, vmax=None, layout=None):
    """Image of ``values`` ``(len(y), len(x))``: power maps, large-scale parameter maps
    (:func:`~propagon.builder.lsp_map`) or random fields. ``layout`` adds its transmitters."""
    ax = _axes(ax)
    im = ax.pcolormesh(x, y, np.asarray(values), shading="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
    _colorbar(ax, im, label)
    if layout is not None:
        T = np.array([t.position for t in layout.tx])
        ax.plot(T[:, 0], T[:, 1], "^", color=ORANGE, mec="white", ms=9)
    ax.set(xlabel="x [m]", ylabel="y [m]")
    ax.set_aspect("equal")
    return ax


def plot_acf(field, extent: float | None = None, ax=None):
    """Autocorrelation of an :class:`~propagon.sos.SoS` field over the distance in x and y."""
    d, _, approx = field.acf_2d(extent)
    ax = plot_map(d, d, approx, "correlation", ax, vmin=-0.2, vmax=1)
    ax.set(xlabel="Δx [m]", ylabel="Δy [m]")
    return ax


# --------------------------------------------------------------------------- #
# satellites
# --------------------------------------------------------------------------- #

def plot_earth(ax=None, step_deg: float = 15.0):
    """The Earth as a sphere with its graticule, in Earth-fixed coordinates in 1000 km."""
    from .orbit import EARTH_RADIUS
    ax = _axes(ax, True)
    lon, lat = np.meshgrid(np.deg2rad(np.arange(-180, 181, step_deg)), np.deg2rad(np.arange(-90, 91, step_deg)))
    R = EARTH_RADIUS / 1e6
    ax.plot_surface(R * np.cos(lat) * np.cos(lon), R * np.cos(lat) * np.sin(lon), R * np.sin(lat),
                    color="#cfe3f8", edgecolor="#9dc3ea", linewidth=0.4, alpha=0.6, rstride=1, cstride=1)
    ax.set(xlabel="x [1000 km]", ylabel="y [1000 km]", zlabel="z [1000 km]")
    ax.set_box_aspect((1, 1, 1))
    return ax


def plot_orbit(constellation, times=None, frame: str = "inertial", ax=None):
    """Satellite orbits around the Earth and the positions at the first time.

    ``times`` in seconds (default: one period of the slowest satellite). ``frame`` is
    ``"inertial"`` or ``"earth"`` (rotating with the Earth)."""
    if frame not in ("inertial", "earth"):
        raise ValueError("frame must be 'inertial' or 'earth'")
    ax = plot_earth(ax)
    t = np.linspace(0, float(np.max(constellation.orbit_period())), 181) if times is None else times
    P = (constellation.eci(t) if frame == "inertial" else constellation.ecef(t)) / 1e6
    for s in P.reshape(-1, P.shape[-2], 3):
        ax.plot(*s.T, color=GREY, lw=0.7)
        ax.plot(*s[0], "o", color=ORANGE, ms=4)
    m = np.abs(P).max()
    ax.set(xlim=(-m, m), ylim=(-m, m), zlim=(-m, m))
    return ax


def plot_ground_track(constellation, times, ue=None, ax=None):
    """Sub-satellite points over longitude and latitude; ``ue`` marks a user ``(lat, lon)``."""
    ax = _axes(ax)
    lat, lon, _ = constellation.ground_track(times)
    for a, b in zip(np.atleast_2d(lat), np.atleast_2d(lon)):
        cut = np.flatnonzero(np.abs(np.diff(b)) > 180) + 1       # the track leaves the map on one side
        ax.plot(np.insert(b, cut, np.nan), np.insert(a, cut, np.nan), color=BLUE, lw=1)
        ax.plot(b[0], a[0], "o", color=ORANGE, ms=5)
    if ue is not None:
        ax.plot(ue[1], ue[0], "s", color=GREEN, ms=8, label="user")
        ax.legend()
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="longitude [deg]", ylabel="latitude [deg]",
           xticks=range(-180, 181, 60), yticks=range(-90, 91, 30))
    ax.grid(alpha=0.3)
    return ax
