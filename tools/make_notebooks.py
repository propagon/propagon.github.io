"""Write the tutorial notebooks in notebooks/ (each opens in Google Colab).

    python3 tools/make_notebooks.py                    # write the .ipynb files (no outputs)
    python3 tools/make_notebooks.py --run --kernel K   # also execute them in Jupyter kernel K
                                                       # (with propagon, matplotlib installed)

The notebooks live in this public website repository so that Colab can open them and
anyone can download them from https://propagon.github.io/notebooks/.

The first code cell of every notebook installs Propagon from PyPI, so the notebooks run
in Colab, Kaggle or any fresh Jupyter environment. Edit the cells here, not the .ipynb files.
"""
import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks"
REPO = "propagon/propagon.github.io"
INSTALL = "%pip install -q propagon matplotlib   # a few seconds; skip if Propagon is already installed"
SETUP = """import numpy as np
import matplotlib.pyplot as plt
import propagon as pg

plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
print("Propagon", pg.__version__)"""


def badge(name):
    return (f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")


NOTEBOOKS = {}


def notebook(name, title, intro, cells, setup=SETUP):
    NOTEBOOKS[name] = (title, intro, cells, setup)


notebook("01_getting_started.ipynb", "Getting started with Propagon",
"""A base station and a user walking past it in the 3GPP urban macro (UMa) scenario at 3.5 GHz.
You will make the channel, look at what it contains, and plot it over time, frequency and delay.

Docs: [Quick start](https://propagon.github.io/docs/quickstart/) ·
[Channel object](https://propagon.github.io/docs/channel/)""", [
("md", "## 1. Make a channel\nA simulation is a scenario, a carrier frequency and a seed. The same seed always gives the same channel."),
("code", """sim = pg.Simulation("UMa", fc=3.5e9, seed=7)

bs = pg.Transmitter(position=[0, 0, 25],
                    array=pg.AntennaArray(rows=4, cols=4, polarization="X", element="3gpp"),
                    orientation=(0, 10, 0))          # bearing, downtilt, slant [deg]

track = pg.Track.linear(start=[120, 40, 1.5], heading=90, distance=10, speed=3, spacing=0.02)
ue = pg.Receiver(track, array=pg.AntennaArray(1, 2, "X", "omni"))

ch = sim.run(bs, ue)
print("state:", ch.state, "| paths:", ch.n_paths, "| coeff shape (time, rx, tx, paths):", ch.shape)
print(f"path loss + shadowing {ch.loss_db[0]:.1f} dB, rms delay spread {ch.rms_delay_spread() * 1e9:.0f} ns")"""),
("note", """The link is **NLOS**: at about 130 m from the mast the user has no line of sight, which is the likely state in urban macro at this distance. The channel has **24 paths**: the clusters of TR 38.901, with the two strongest split into sub-clusters. The coefficient array is (501, 4, 32, 24): 501 positions along the 10 m walk (one every 2 cm), 4 receive ports (2 cross-polarized elements), 32 transmit ports (4×4 cross-polarized) and 24 paths. Path loss plus shadowing is **108.6 dB**, and the **rms delay spread of 257 ns** is a normal value for NLOS urban macro (the TR 38.901 median at 3.5 GHz is about 400 ns, with a wide spread around it)."""),
("md", "## 2. Power delay profile\n`ch.coeff` holds the complex path coefficients and `ch.delays` the path delays."),
("code", """p = (np.abs(ch.coeff[0]) ** 2).mean(axis=(0, 1))          # power per path, first snapshot
p_db = 10 * np.log10(p / p.max())
plt.stem(ch.delays[0] * 1e9, p_db, bottom=-40)
plt.xlabel("delay (ns)"); plt.ylabel("relative power (dB)"); plt.title("Power delay profile")
plt.ylim(-40, 3); plt.show()"""),
("note", """Each stem is one path. The first arrives at about 430 ns, not at zero: Propagon uses absolute delays, and 430 ns is the travel time over the 130 m from the base station. Power generally falls with extra delay, as the 3GPP model prescribes (an exponential power-delay decay with random shadowing per cluster): the strongest clusters arrive in the first 600 ns, and weak late echoes from distant scatterers come up to 1.8 µs. The delay spread printed above summarises this spread of arrival times in one number."""),
("md", "## 3. OFDM channel over time and frequency\n`frequency_response` gives the channel matrix on every subcarrier, shape (time, subcarrier, rx, tx)."),
("code", """H = ch.frequency_response(bandwidth=100e6, n_subcarriers=273)
print("H:", H.shape)
f_mhz = np.linspace(-50, 50, H.shape[1])
d_m = 0.02 * np.arange(H.shape[0])
g = 20 * np.log10(np.abs(H[:, :, 0, 0]))               # one antenna pair
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k in (0, 100, 200):
    ax[0].plot(f_mhz, g[k], label=f"after {d_m[k]:.0f} m")
ax[0].set_xlabel("frequency offset (MHz)"); ax[0].set_ylabel("gain (dB)"); ax[0].legend()
ax[0].set_title("Frequency selectivity")
ax[1].plot(d_m, g[:, 136]); ax[1].set_xlabel("distance walked (m)")
ax[1].set_title("Fading at the centre subcarrier")
plt.tight_layout(); plt.show()"""),
("note", """**Left:** across 100 MHz the gain swings by 20 to 30 dB. The notches are frequencies where paths add up out of phase. With a 257 ns delay spread the coherence bandwidth is only about 1/(5 × 257 ns) ≈ 0.8 MHz, so the band holds many independent fades. This is why OFDM equalises every subcarrier separately. The three curves look completely different after only 2 m, because small-scale fading decorrelates over about half a wavelength (4 cm at 3.5 GHz).
**Right:** along the walk the gain dips 20 to 30 dB below its average many times per metre, the Rayleigh-like fading of an NLOS link. The slowly varying level underneath (around −108 dB) is path loss plus shadowing, which hardly changes over 10 m."""),
("md", "## 4. Save the result\nThe channel is saved as a compressed NumPy file and loads back as a `Channel`."),
("code", """ch.save("channel.npz")
again = pg.Channel.load("channel.npz")
print(again.shape, np.allclose(again.coeff, ch.coeff))"""),
("note", """`True`: the file reproduces the coefficients exactly, so a channel can be generated once and reused, for example to train or compare receivers on identical data."""),
("md", "Next: [02 Scenarios and path loss](https://colab.research.google.com/github/propagon/propagon.github.io/blob/main/notebooks/02_scenarios_path_loss.ipynb)"),
])

notebook("02_scenarios_path_loss.ipynb", "Scenarios and path loss",
"""Every TR 38.901 scenario exposes its LOS probability and path loss model. This notebook
compares them and then runs a drop of users to see the spread of path loss and delay spread.

Docs: [Scenarios](https://propagon.github.io/docs/scenarios/)""", [
("md", "## 1. LOS probability"),
("code", """d = np.linspace(10, 1000, 200)
for name in ["UMa", "UMi", "RMa", "SMa"]:
    sc = pg.get_scenario(name)
    plt.plot(d, [sc.los_probability(x, 1.5) for x in d], label=name)
plt.xlabel("2D distance (m)"); plt.ylabel("LOS probability"); plt.legend(); plt.show()"""),
("note", """**UMa and UMi drop fastest:** past about 200 m a user is almost never in line of sight, because buildings block the street. **RMa and SMa keep LOS much longer**, since rural and suburban areas are open and buildings are low. Each link's LOS state is drawn from this probability, and it is the largest single effect on the channel: it decides the path-loss formula, the K-factor and the delay and angle spreads."""),
("md", "## 2. Path loss at 3.5 GHz\n`pathloss(d2d, d3d, h_bs, h_ut, fc_ghz, los)` returns the mean path loss and the shadowing standard deviation."),
("code", """h_bs = {"UMa": 25, "UMi": 10, "RMa": 35}
for name, hb in h_bs.items():
    sc = pg.get_scenario(name)
    for los, style in ((True, "-"), (False, "--")):
        pl = [sc.pathloss(x, np.hypot(x, hb - 1.5), hb, 1.5, 3.5, los=los)[0] for x in d]
        plt.plot(d, pl, style, label=f"{name} {'LOS' if los else 'NLOS'}")
plt.xscale("log"); plt.xlabel("2D distance (m)"); plt.ylabel("path loss (dB)")
plt.legend(ncol=2); plt.show()"""),
("note", """Solid lines are LOS, dashed lines NLOS. **At the same distance NLOS is 20 to 30 dB worse** and gets worse faster: its slope is about 35 to 40 dB per decade of distance, against about 20 to 25 dB in LOS. The bend in the LOS curves is the **breakpoint distance**, where the ground-reflected wave starts to cancel the direct one and the slope steepens to 40 dB per decade. RMa NLOS stays lower than UMa and UMi because the rural mast is high (35 m) and there are few obstacles."""),
("md", "## 3. A drop of users\nStatic users are tracks with one point. `large_scale` returns only the LOS state, large-scale parameters and loss, which is fast."),
("code", """sim = pg.Simulation("UMi", fc=3.5e9, seed=1)
bs = pg.Transmitter([0, 0, 10], pg.AntennaArray.omni())
rng = np.random.default_rng(0)
xy = rng.uniform(-300, 300, (300, 2))
xy = xy[np.hypot(*xy.T) > 20]
res = [sim.large_scale(bs, pg.Receiver(position=(x, y, 1.5))) for x, y in xy]
loss = np.array([r["loss_db"][0] for r in res])
los = np.array([bool(r["los"]) for r in res])
plt.scatter(*xy.T, c=loss, cmap="magma_r", s=14)
plt.colorbar(label="path loss + shadowing (dB)")
plt.scatter(*xy[los].T, facecolors="none", edgecolors="c", s=50, label="LOS users")
plt.plot(0, 0, "c^", ms=12, label="base station"); plt.axis("equal"); plt.legend(); plt.show()
print(f"LOS share {los.mean():.0%}, median loss {np.median(loss):.1f} dB")"""),
("note", """Only **7 % of the users are in LOS** (white circles), all close to the small cell, as the UMi curve above predicts. Loss grows with distance, but not smoothly: at the same distance it varies by ±8 dB or more, because shadowing in UMi NLOS has a standard deviation of 7.8 dB. Neighbouring users still tend to share a colour: shadowing is **spatially correlated** (decorrelation distance 13 m in UMi NLOS), so two phones a few metres apart see similar large-scale conditions. The median loss of 117 dB tells you how much link budget a typical user in this 600 × 600 m area needs."""),
])

notebook("03_moving_users.ipynb", "Moving users: tracks, Doppler and long drives",
"""Real users move, and so does their channel. This notebook builds user tracks (straight
lines, turns, circles and random street drives), shows how speed turns into Doppler, follows a
car on a long drive through LOS and NLOS areas, and lets both ends move (vehicle to vehicle).

Docs: [Tracks and nodes](https://propagon.github.io/docs/tracks/) ·
[Long tracks and segments](https://propagon.github.io/docs/segments/) ·
[Dual mobility](https://propagon.github.io/docs/dual-mobility/) ·
[Concepts](https://propagon.github.io/docs/concepts/)""", [
("md", "## 1. Four kinds of track\nA `Track` is a list of positions with a time stamp for each, so it also fixes the speed. `face_heading` (on by default) turns the user's antenna array to face the direction of travel."),
("code", """fc = 3.5e9
lam = 3e8 / fc                                           # wavelength, 8.6 cm
tracks = {
    "linear: walk along a street":   pg.Track.linear([-100, 40, 1.5], heading=0, distance=200, speed=1.4, spacing=0.1),
    "waypoints: turn a corner":      pg.Track.from_waypoints([[60, -80, 1.5], [60, 60, 1.5], [-60, 60, 1.5]], speed=1.4, spacing=0.1),
    "circular: loop around the mast": pg.Track.circular(radius=50, center=(0, 0, 1.5), speed=1.4, spacing=0.1),
    "street: random drive":          pg.Track.street(start=(-120, -120, 1.5), length=500, speed=10, spacing=0.5, rng=2),
}
fig, ax = plt.subplots(figsize=(7, 7))
for name, tr in tracks.items():
    ax.plot(tr.positions[:, 0], tr.positions[:, 1], lw=2, label=f"{name} ({tr.times[-1]:.0f} s)")
    ax.plot(*tr.positions[0, :2], "ko", ms=4)
ax.plot(0, 0, "c^", ms=14, label="base station")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
ax.set_title("User tracks (black dot = start)"); plt.show()"""),
("note", """Each coloured line is one user's route, starting at the black dot; the legend gives how long each takes. The three walks use 1.4 m/s (normal walking speed), so the 200 m straight walk takes about 143 s. The street drive is generated at random: straight blocks of 50 to 300 m with 90° turns at crossings, the way a car moves through a city grid, at 10 m/s (36 km/h). Any of these tracks can be given to `pg.Receiver`, and the simulator then produces one channel snapshot per position."""),
("md", "## 2. Speed becomes Doppler\nWe let the same user walk (1.4 m/s) and drive (16.7 m/s = 60 km/h) over the same 10 m, sampled every eighth of a wavelength, and look at the Doppler spectrum of the channel: the Fourier transform of the channel over time."),
("code", """sim = pg.Simulation("UMi", fc=fc, seed=3)
bs = pg.Transmitter([0, 0, 10], pg.AntennaArray.omni())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for v, label in ((1.4, "walking, 1.4 m/s"), (16.7, "driving, 60 km/h")):
    tr = pg.Track.linear([80, 30, 1.5], heading=90, distance=10, speed=v, spacing=lam / 8)
    ch = sim.run(bs, pg.Receiver(tr, pg.AntennaArray.omni()), segment_length=None)
    h = ch.frequency_response(1e6, 1)[:, 0, 0, 0]              # narrowband channel over time
    ax[0].plot(tr.distances, 20 * np.log10(np.abs(h)), lw=1, ls="-" if v < 5 else "--", label=label)
    dt = tr.times[1] - tr.times[0]
    S = np.fft.fftshift(np.abs(np.fft.fft(h * np.hanning(h.size))) ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(h.size, dt))
    line, = ax[1].plot(f, 10 * np.log10(S / S.max()), lw=1, label=label)
    fd = v / lam                                               # maximum Doppler shift
    ax[1].axvline(fd, color=line.get_color(), ls="--"); ax[1].axvline(-fd, color=line.get_color(), ls="--")
    print(f"{label}: state {ch.state}, maximum Doppler v/lambda = {fd:.0f} Hz, "
          f"10 m take {tr.times[-1]:.2f} s")
ax[0].set_xlabel("distance travelled (m)"); ax[0].set_ylabel("gain (dB)"); ax[0].legend()
ax[0].set_title("Same 10 m, two speeds")
ax[1].set_xlim(-260, 260); ax[1].set_ylim(-40, 2); ax[1].set_xlabel("Doppler frequency (Hz)")
ax[1].set_ylabel("relative power (dB)"); ax[1].set_title("Doppler spectrum (dashed: ±v/λ)"); ax[1].legend()
plt.tight_layout(); plt.show()"""),
("note", """The left plot shows the gain against distance, and the two curves lie exactly on top of each other: both users pass through the same fades at the same places, because the channel depends on where you are, not when. Fades are about half a wavelength (4 cm) apart. What changes is time: the walker needs 7.1 s for the 10 m and the car 0.6 s, so the car's fades come 12 times faster. The right plot shows what that means in frequency: the walker's spectrum fits inside ±16 Hz and the car's inside ±195 Hz, the maximum Doppler shift v/λ (dashed lines). Power spreads across the whole band because the paths arrive from many directions, and each direction gives its own shift v·cos(angle)/λ. This is why Propagon anchors every path to a scatterer: Doppler follows from geometry instead of being added as a separate model. A receiver has to track the channel faster than the inverse of this spread: about every 5 ms when driving, against every 60 ms when walking."""),
("md", "## 3. A long drive: LOS, NLOS and segments\nLong tracks are split into 20 m segments. Each segment gets its own LOS state and clusters from spatially consistent random fields, and neighbouring segments cross-fade so there are no jumps."),
("code", """drive = tracks["street: random drive"]
ch = sim.run(bs, pg.Receiver(drive, pg.AntennaArray.omni()))
d = drive.distances if hasattr(drive, "distances") else np.arange(ch.shape[0]) * 0.5
gain = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(axis=(1, 2, 3)))
p = (np.abs(ch.coeff) ** 2).sum(axis=(1, 2)); tau = ch.delays
m = (p * tau).sum(1) / p.sum(1)
ds = np.sqrt((p * (tau - m[:, None]) ** 2).sum(1) / p.sum(1)) * 1e9
dist = np.hypot(drive.positions[:, 0], drive.positions[:, 1])

fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].plot(d, dist); ax[0].set_ylabel("distance to BS (m)")
ax[1].plot(d, gain, lw=0.8); ax[1].set_ylabel("channel gain (dB)")
ax[2].plot(d, ds, lw=0.8); ax[2].set_ylabel("rms delay spread (ns)"); ax[2].set_xlabel("distance driven (m)")
for s in ch.segments:
    if s["state"] == "LOS":
        for a in ax:
            a.axvspan(d[s["start"]], d[min(s["stop"], len(d)) - 1], color="g", alpha=0.12)
plt.tight_layout(); plt.show()
states = [s["state"] for s in ch.segments]
print(len(states), "segments:", " ".join(states))"""),
("note", """The car drives 500 m and the track is split into 25 segments (printed at the bottom). Green bands are the LOS segments: they come when the car passes close to the base station, where the UMi LOS probability is high, and they come in a run of neighbouring segments because the LOS state is spatially consistent rather than drawn independently. In LOS the gain jumps up by about 20 dB and the delay spread falls below 100 ns, since one direct path dominates. Back in NLOS the gain drops again and the delay spread rises to a few hundred ns. Between segments the cross-fade blends the old and new clusters smoothly, so there are no jumps that a real receiver would never see."""),
("md", "## 4. Random walks\nPeople in a square or a mall do not follow a route: they wander. In the **random walk** mobility model a user walks for a while in one direction, then turns by a random angle and walks on. `pg.Track.random_walk` does this, keeping the user inside an area by bouncing off its edges. `pg.Track.random_waypoint` is the other classic model: walk straight to a random point, pause, pick the next point. (Both arrive with the next Propagon release; until then the cell below uses a few lines of NumPy that do the same.)"),
("code", """def random_walk(start, duration, speed=1.4, leg_time=10.0, max_turn=180.0, area=None, spacing=0.1, rng=None):
    if hasattr(pg.Track, "random_walk"):                    # Propagon 2.2 and later
        return pg.Track.random_walk(start=start, duration=duration, speed=speed, leg_time=leg_time,
                                    max_turn=max_turn, area=area, spacing=spacing, rng=rng)
    rng = np.random.default_rng(rng)                         # same model in plain NumPy
    p, h, t = np.array(start, float), rng.uniform(-np.pi, np.pi), 0.0
    pts, ts = [p.copy()], [0.0]
    while t < duration - 1e-9:
        if len(pts) > 1:
            h += np.deg2rad(rng.uniform(-max_turn, max_turn))
        n = max(int(np.ceil(speed * min(leg_time, duration - t) / spacing)), 1)
        step = speed * min(leg_time, duration - t) / n
        for _ in range(n):
            d = np.array([np.cos(h), np.sin(h)]); q = p[:2] + step * d
            if area is not None:                             # bounce off the edges
                for k in range(2):
                    lo, hi = area[k]
                    if not lo <= q[k] <= hi:
                        q[k] = 2 * (lo if q[k] < lo else hi) - q[k]; d[k] = -d[k]
                h = np.arctan2(d[1], d[0])
            p = np.array([q[0], q[1], p[2]]); t += step / speed
            pts.append(p.copy()); ts.append(t)
    return pg.Track(np.array(pts), np.array(ts)).calc_orientation()

area = ((20, 120), (-50, 50))                                # a 100 m x 100 m square east of the mast
walkers = {f"user {k + 1}": random_walk((70, 0, 1.5), duration=300, area=area, rng=k) for k in range(3)}
walkers["smooth walker (max_turn 30°)"] = random_walk((70, 0, 1.5), duration=300, max_turn=30, area=area, rng=7)

fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.4]})
for name, tr in walkers.items():
    ax[0].plot(tr.positions[:, 0], tr.positions[:, 1], lw=1.2, label=name)
    ch = sim.run(bs, pg.Receiver(tr, pg.AntennaArray.omni()))
    g = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(axis=(1, 2, 3)))
    k = max(1, int(1 / 0.1 / 1.4))                           # smooth over about 1 m
    ax[1].plot(tr.times[: len(g) - k + 1], np.convolve(g, np.ones(k) / k, "valid"), lw=1, label=name)
    los = np.mean([s["state"] == "LOS" for s in ch.segments])
    print(f"{name}: walked {tr.length:.0f} m in {tr.times[-1]:.0f} s, "
          f"{len(ch.segments)} segments, {los:.0%} of them LOS, gain {g.min():.0f} to {g.max():.0f} dB")
ax[0].add_patch(plt.Rectangle((20, -50), 100, 100, fill=False, ls=":", color="gray"))
ax[0].plot(70, 0, "ko"); ax[0].plot(0, 0, "c^", ms=12, label="base station")
ax[0].set_aspect("equal"); ax[0].set_xlim(-10, 130); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3); ax[0].set_title("Five minutes of random walking")
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("channel gain, 1 m average (dB)"); ax[1].set_title("What each user receives")
plt.tight_layout(); plt.show()"""),
("note", """Every walker starts at the black dot and walks 420 m in five minutes inside the dotted square, turning every 10 s. The three "users" turn by any angle, so their paths zigzag and double back on themselves. The smooth walker turns by at most 30° per leg, so it keeps going and sweeps much more of the square in long arcs. That is the difference between a person browsing a market and one crossing a plaza.
On the right, all four curves start at the same gain (about −78 dB): they stand at the same place, and Propagon's channels are spatially consistent, so the same place gives the same large-scale channel. Then they separate. Each walk switches between **LOS and NLOS** many times (the printout counts 19 to 48 % LOS segments). Each switch moves the gain by 20 to 40 dB within a few metres, the cliffs in the plot, much more than the change in distance to the mast (20 to 130 m) alone would cause. A system simulation with random walkers therefore exercises handovers, link adaptation and beam tracking much harder than users on fixed routes. The same seed (`rng`) always gives the same walk, so studies stay reproducible."""),
("md", "## 5. Both ends move: vehicle to vehicle\nGive the transmitter a track too. The two tracks need one snapshot each per time step."),
("code", """fig, ax = plt.subplots(figsize=(8, 4))
for name, heading_rx in (("same direction", 0), ("towards each other", 180)):
    txt = pg.Track.linear([0, 0, 1.5], heading=0, distance=5, speed=20, spacing=lam / 8)
    rxt = pg.Track.linear([50, 5, 1.5], heading=heading_rx, distance=5, speed=20, spacing=lam / 8)
    c = sim.run(pg.Transmitter(track=txt), pg.Receiver(rxt), segment_length=None)
    h = c.frequency_response(1e6, 1)[:, 0, 0, 0]
    dt = txt.times[1] - txt.times[0]
    S = np.fft.fftshift(np.abs(np.fft.fft(h * np.hanning(h.size))) ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(h.size, dt))
    ax.plot(f, 10 * np.log10(S / S.max()), lw=1, label=f"{name} ({c.state})")
    print(f"{name}: {c.state}, power-weighted mean |Doppler| {np.sum(S * abs(f)) / S.sum():.0f} Hz")
fmax = 2 * 20 / lam
ax.axvline(fmax, color="k", ls="--"); ax.axvline(-fmax, color="k", ls="--")
ax.set_xlim(-560, 560); ax.set_ylim(-40, 2); ax.set_xlabel("Doppler frequency (Hz)")
ax.set_ylabel("relative power (dB)"); ax.set_title("Two cars at 20 m/s (dashed: ±2v/λ)"); ax.legend(); plt.show()"""),
("note", """With both cars moving, Doppler can reach twice the single-ended value, 2v/λ ≈ 467 Hz (dashed). How much of that range is used depends on the geometry. Both links are LOS, so each spectrum has one strong line: the direct path. Cars driving the same way keep their distance, so the direct path sits at 0 Hz and only scattered paths are shifted (up to about ±150 Hz here). Cars approaching each other close the gap at 40 m/s, so the direct path appears at the maximum +467 Hz and the scattered paths fill the range below it. Propagon gets this from geometry: each path leaves the transmitter towards a first-bounce scatterer and arrives from a last-bounce scatterer, and the movement of both ends changes every path length."""),
("md", "## Going further\n* `pg.Track.circular` and `from_waypoints` take `face_heading=False` to keep a fixed array orientation.\n* `sim.run(..., segment_length=None)` turns segments off for short tracks, as above.\n* Propagon System 1.1 adds user mobility to whole networks; it reaches PyPI with the next Propagon release."),
])

notebook("04_mimo_antennas.ipynb", "Antennas and MIMO",
"""Antenna arrays, their patterns, and what a MIMO channel offers: singular values and capacity.

Docs: [Antennas](https://propagon.github.io/docs/antennas/) ·
[Antenna toolbox](https://propagon.github.io/docs/antenna-toolbox/)""", [
("md", "## 1. Element patterns\n`array_gain_db(array, theta, phi, orientation)` is the element gain towards any direction (zenith angle theta, azimuth phi, in degrees). The array needs its carrier frequency `fc`."),
("code", """ang = np.linspace(-180, 180, 361)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for element in ["3gpp", "dipole", "omni"]:
    arr = pg.AntennaArray(1, 1, "V", element, fc=3.5e9)
    ax[0].plot(ang, pg.array_gain_db(arr, np.full_like(ang, 90.0), ang, (0, 0, 0)), label=element)
    th = np.linspace(0, 180, 181)
    ax[1].plot(th, pg.array_gain_db(arr, th, np.zeros_like(th), (0, 0, 0)), label=element)
ax[0].set_xlabel("azimuth at the horizon (deg)"); ax[1].set_xlabel("zenith angle at boresight (deg)")
for a in ax:
    a.set_ylabel("gain (dBi)"); a.set_ylim(-30, 12); a.legend()
plt.tight_layout(); plt.show()"""),
("note", """The **3GPP sector element** (blue) has 8 dBi at boresight (azimuth 0°, zenith 90°), a 65° half-power beamwidth, and falls to −22 dBi behind it (8 dBi minus the 30 dB front-to-back limit of TR 38.901). It is the element of a three-sector base station. The **dipole** (orange) is omnidirectional in azimuth with about 2 dBi, but has nulls straight up and down (zenith 0° and 180°): a typical handset or IoT antenna. The **omni** element (green) is 0 dBi everywhere, an ideal reference rather than a real antenna."""),
("md", "## 2. MIMO singular values and capacity"),
("code", """sim = pg.Simulation("UMa", fc=3.5e9, seed=11)
bs = pg.Transmitter([0, 0, 25], pg.AntennaArray(2, 4, "X", "3gpp"), orientation=(0, 10, 0))
ue = pg.Receiver(pg.Track.static([150, 60, 1.5]), pg.AntennaArray(1, 2, "X", "omni"))
ch = sim.run(bs, ue)
H = ch.frequency_response(20e6, 52)[0]                  # (subcarrier, rx, tx)
H = H / np.sqrt(np.mean(np.abs(H) ** 2))                 # normalise the average gain
s = np.linalg.svd(H, compute_uv=False)                   # (subcarrier, rank)
print(ch.state, "| H per subcarrier:", H.shape[1:], "| mean singular values^2 (dB):",
      np.round(10 * np.log10((s ** 2).mean(0)), 1))
snr_db = np.arange(-10, 31, 2)
cap = [np.mean(np.log2(np.linalg.det(np.eye(H.shape[1]) + 10 ** (x / 10) / H.shape[2] * H @ H.conj().transpose(0, 2, 1))).real) for x in snr_db]
plt.plot(snr_db, cap, label=f"{H.shape[1]}x{H.shape[2]} MIMO")
plt.plot(snr_db, np.log2(1 + 10 ** (snr_db / 10)), "--", label="SISO AWGN")
plt.xlabel("SNR (dB)"); plt.ylabel("capacity (bit/s/Hz)"); plt.legend(); plt.show()"""),
("note", """The 4×16 channel has **4 eigenmodes**, as many as its smaller side, with gains of 15.6, 13.3, 7.0 and 2.5 dB relative to one antenna pair. The two strong modes come mainly from the two polarizations, which act as two nearly separate channels. The two weaker ones come from the angular spread of the NLOS link. In the capacity plot, MIMO is ahead of a single antenna even at −10 dB SNR, through array gain from the 16 transmit ports. At high SNR its slope is about 4 times the SISO slope, because the channel carries 4 parallel data streams. Around 13 bit/s/Hz more per 10 dB is the multiplexing gain that 5G and 6G massive MIMO exploits."""),
])

notebook("05_ray_tracing_city.ipynb", "Ray tracing a real city block",
"""Site-specific channels on real buildings: the block around 1130 S Michigan Ave in Chicago
(Overture Maps building data, downloaded from the Propagon website). We trace paths to a few users,
draw a coverage map and turn the paths into a MIMO channel.

Docs: [3D site maps](https://propagon.github.io/docs/site-maps/) ·
[Ray tracer](https://propagon.github.io/docs/ray-tracing/) ·
[Coverage](https://propagon.github.io/docs/coverage/)""", [
("code", """import urllib.request
url = "https://propagon.github.io/py/data/chicago_south_loop.geojson"
urllib.request.urlretrieve(url, "chicago.geojson")
scene = pg.from_geojson("chicago.geojson", center=(41.8685, -87.6244), radius_m=150)
print(scene.summary()["n_buildings"], "buildings")
print(pg.ATTRIBUTION["overture"])"""),
("note", """27 real buildings within 150 m of 1130 S Michigan Ave, with footprints and heights from Overture Maps (the attribution line is required by the data licences). Building heights come from the map data, so tall towers and low buildings block signals differently."""),
("md", "## 1. Trace paths"),
("code", """rt = pg.RayTracer(scene, max_depth=2, diffraction=True, scattering=True, roughness=0.002)
tx = np.array([12.0, -20.0, 25.0])                       # a street-side small cell
rx = np.array([[40.0, 60.0, 1.5], [60.0, 40.0, 1.5], [40.0, -60.0, 1.5]])
paths = rt.trace(tx, rx, fc=28e9)
for i in range(len(rx)):
    print(f"RX {i}: {paths.n_paths[i]} paths, gain {paths.gain_db()[i]:.1f} dB, "
          f"delay spread {paths.delay_spread()[i] * 1e9:.0f} ns, LOS {paths.los()[i]}")"""),
("note", """All three users are in **LOS** of the street-side small cell. Each receives about **425 paths**: the direct path, reflections from facades and the ground (up to two bounces), diffraction around building edges, and many weak diffuse-scattering paths from the rough walls. **Delay spreads are short, 12 to 15 ns**, typical of LOS street canyons at 28 GHz, where the direct path carries most of the power. Compare that with the 257 ns of the statistical NLOS macro link in notebook 01."""),
("md", "## 2. Coverage map at 28 GHz"),
("code", """x = np.linspace(-140, 140, 57)
cov = rt.coverage(tx, x, x, z=1.5, fc=28e9)
g = np.where(np.isfinite(cov["gain_db"]), cov["gain_db"], np.nan)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(g, origin="lower", extent=[x[0], x[-1], x[0], x[-1]], cmap="inferno", vmin=-150, vmax=-70)
for b in scene.buildings:
    fp = np.vstack([b.footprint, b.footprint[:1]])
    ax.fill(fp[:, 0], fp[:, 1], color="#888", alpha=0.6, lw=0.5)
ax.plot(*tx[:2], "c^", ms=12); ax.set_xlim(x[0], x[-1]); ax.set_ylim(x[0], x[-1])
fig.colorbar(im, label="path gain (dB)"); ax.set_title("Ray-traced coverage, 28 GHz"); plt.show()"""),
("note", """Bright areas (−80 to −100 dB) are the open street in front of the cell, on the east side of the map. West of the buildings the gain falls below −150 dB (black): at 28 GHz walls block almost everything, and with at most two bounces little energy reaches round the corner. **This is why mmWave networks need dense small cells.** White pixels are inside buildings and are not computed. The narrow brighter fingers that reach into the dark area are gaps between buildings, where reflections get through. A statistical model cannot draw a map like this: it knows the probability of LOS, not where the buildings are."""),
("md", "## 3. From paths to a MIMO channel"),
("code", """bs = pg.AntennaArray(rows=4, cols=8, polarization="X", element="3gpp")
ch = paths.to_channel(tx_array=bs, rx_index=[0])[0]
H = ch.frequency_response(100e6, 64)
print("H shape (time, subcarrier, rx, tx):", H.shape)"""),
("note", """The ray-traced paths become a normal Propagon `Channel`: 1 snapshot, 64 subcarriers, 1 receive antenna and 64 transmit ports (4 × 8 elements, 2 polarizations each). From here every tool of the other notebooks works the same way on site-specific channels: frequency responses, MIMO, saving, datasets and link-level simulation."""),
])

notebook("06_satellites_ntn.ipynb", "Satellite channels (NTN)",
"""A LEO satellite at 600 km passes over a pedestrian in an urban street at 2 GHz, using the
TR 38.811 non-terrestrial network model. Path loss, LOS state and Doppler follow the pass.

Docs: [Satellites (NTN)](https://propagon.github.io/docs/ntn/) ·
[Orbits](https://propagon.github.io/docs/orbits/)""", [
("code", """from propagon import ntn

ue_pos = (0.0, 0.0, 1.5)
t = np.arange(-120.0, 120.0, 0.5)
track = ntn.satellite_pass(600e3, t, max_elevation_deg=90, ue_position=ue_pos)
sat = pg.Transmitter(track=track, array=ntn.satellite_antenna(10), name="leo")
ue = pg.Receiver(pg.Track(np.tile(ue_pos, (t.size, 1)), t), pg.AntennaArray.omni())
ch = pg.Simulation("NTN-Urban", fc=2e9, seed=4).run(sat, ue)

el = ntn.elevation_of(track.positions, ue_pos)
gain = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(axis=(1, 2, 3)))
doppler = np.array([ntn.satellite_doppler_hz(2e9, e, 600e3) for e in el]) * np.sign(-t)

fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
ax[0].plot(t, el); ax[0].set_ylabel("elevation (deg)")
ax[1].plot(t, gain); ax[1].set_ylabel("channel gain (dB)")
ax[2].plot(t, doppler / 1e3); ax[2].set_ylabel("Doppler (kHz)"); ax[2].set_xlabel("time (s)")
plt.tight_layout(); plt.show()"""),
("note", """**Top:** the satellite rises from 30° elevation, passes straight overhead at t = 0 and sets again. **Middle:** the channel gain follows it, best overhead (about −119 dB) and about 5 dB lower at 30° elevation, because the slant range grows from 600 km to about 1,100 km and the free-space loss with it. The small ripples are the urban street's multipath. **Bottom:** the Doppler shift runs from about +40 kHz while the satellite approaches to −40 kHz as it leaves, through zero overhead. At 7.6 km/s orbital speed, a 2 GHz carrier shifts by tens of kHz, far more than any terrestrial user causes, so NTN terminals pre-compensate it from the known orbit."""),
("md", "## Link level: NTN-TDL-C with the satellite Doppler shift"),
("code", """tdl = ntn.ntn_tdl("NTN-TDL-C", delay_spread=50e-9, fc=2e9, times=np.arange(0, 0.01, 1e-5),
                  ue_speed=3 / 3.6, elevation_deg=50, altitude_m=600e3, rng=1)
print("tap delays (ns):", np.round(tdl["delays"] * 1e9, 1))
print(f"satellite Doppler {tdl['doppler_sat'] / 1e3:.1f} kHz")"""),
("note", """NTN-TDL-C is the TR 38.811 link-level model for a LOS satellite link: a strong first tap and a weak echo, here 741 ns later (the model's normalised delays scaled by the 50 ns delay spread). The satellite adds a **29.6 kHz** Doppler shift at 50° elevation. The pedestrian's own movement at 3 km/h adds only about 6 Hz, so the satellite's motion dominates by a factor of about 5,000."""),
])

notebook("07_ai_datasets.ipynb", "AI/ML datasets (TR 38.843)",
"""Training data for AI-native air interfaces with the 3GPP TR 38.843 evaluation assumptions:
CSI compression, beam prediction and positioning. We generate small datasets, score a simple
non-AI baseline, and hand the data to PyTorch.

Docs: [AI/ML datasets](https://propagon.github.io/docs/ai-datasets/)""", [
("code", """import warnings
from propagon import ai
warnings.simplefilter("ignore")

csi = ai.csi_dataset(100, seed=1)
print(csi.summary())"""),
("note", """Each of the 100 samples is one user. `H` is the channel on every resource block (55 here) between the 4 UE antennas and the 32 base-station ports. `W` holds the 2 dominant eigenvectors (layers) of each of the 14 subbands, the precoders a UE would compress and feed back. Labels such as `position`, `los`, `indoor` and `speed_kmh` come with every sample, so one dataset serves CSI compression, beam prediction and positioning studies."""),
("md", "## Baseline for CSI compression\nKeep the K strongest of the 32 angle-domain (DFT) components of each eigenvector and measure the squared generalized cosine similarity (SGCS). An AI model has to beat this curve."),
("code", """W = csi["W"][:, 0, :, :1, :]                         # layer 1, (UE, subband, 1, 32 ports)
F8, F2 = np.fft.fft(np.eye(8)) / np.sqrt(8), np.fft.fft(np.eye(2)) / np.sqrt(2)
B = np.kron(F8, np.kron(F2, np.eye(2)))              # 2D DFT; ports ordered (column, row, pol)
Ks, sg = [1, 2, 4, 8, 16, 32], []
for K in Ks:
    c = W @ B.conj()
    keep = np.argsort(-np.abs(c), axis=-1)[..., :K]
    m = np.zeros_like(c)
    np.put_along_axis(m, keep, np.take_along_axis(c, keep, -1), -1)
    sg.append(ai.sgcs(m @ B.T, W).mean())
plt.plot(Ks, sg, "o-"); plt.xscale("log", base=2)
plt.xlabel("DFT components kept"); plt.ylabel("mean SGCS"); plt.show()"""),
("note", """SGCS measures how well a reconstructed precoder matches the true one: 1 is perfect, 0 is useless. Keeping only the strongest DFT beam gives 0.42. Keeping 4 gives 0.82 and keeping 8 gives 0.92, so most of the channel's energy sits in a few beam directions. Keeping all 32 is exact (1.0). This curve is the **baseline**: an AI encoder is worth it only if it reaches a higher SGCS than this for the same amount of feedback."""),
("md", "## Save, and load into PyTorch\n`to_torch` returns a `TensorDataset` (complex arrays get a trailing real/imag axis). PyTorch is preinstalled on Colab."),
("code-nosave", """csi.save("csi.npz")
try:
    import torch
    ds = csi.to_torch("W")
    print(len(ds), "samples, first tensor", tuple(ds[0][0].shape))
except ImportError:
    print("PyTorch is not installed here; pip install torch to use to_torch")"""),
])

notebook("08_link_level.ipynb", "Link level with Propagon Link",
"""Propagon Link simulates NR links bit by bit: modulation, OFDM, LDPC coding, channel
estimation and detection. Here: uncoded BER against the exact curves, and the BLER of coded
transport blocks over AWGN and a TDL-C fading channel.

Docs: [Propagon Link](https://propagon.github.io/link/#docs)""", [
("code", """from propagon import cdl
from propagon import link as L
print("Propagon Link", L.__version__)

snr = np.arange(0, 31, 3)
for scheme in ["qpsk", "16qam", "64qam", "256qam"]:
    r = L.run_uncoded(L.Carrier(n_rb=52, scs_khz=30), scheme, snr, domain="time", rng=1)
    line, = plt.semilogy(snr, r.ber, "o", label=scheme)
    plt.semilogy(snr, r.reference["awgn"], "-", color=line.get_color())
plt.ylim(1e-5, 1); plt.xlabel("SNR (dB)"); plt.ylabel("bit error rate")
plt.title("Uncoded BER over AWGN (dots: simulated, lines: exact)"); plt.legend(); plt.show()"""),
("note", """The simulated dots sit on the exact theoretical lines for every modulation, a basic check that the NR modulator, OFDM and detector are correct. Each step up in order (QPSK → 16QAM → 64QAM → 256QAM) carries 2 more bits per symbol but needs about 6 dB more SNR for the same bit error rate, because the constellation points sit closer together. Link adaptation trades between these curves."""),
("md", "## Coded link: BLER over AWGN and TDL-C fading"),
("code", """car = L.Carrier(bandwidth_mhz=20, scs_khz=30)
snr = np.arange(-4.0, 22.0, 2.0)
tdl = cdl.TDL.from_3gpp("C", delay_spread=100e-9)
def drop(r):
    return tdl.channel(fc=3.5e9, speed=3 / 3.6, times=L.channel_times(car, 1), rng=r)
for m in (4, 15):
    awgn = L.run_coded(car, m, "qam64", snr, n_blocks=4, rng=2)
    fading = L.run_coded(car, m, "qam64", snr, channel_factory=drop, n_blocks=8, rng=3)
    line, = plt.semilogy(snr, np.maximum(awgn.bler, 1e-3), "o-", label=f"MCS {m}, AWGN")
    plt.semilogy(snr, np.maximum(fading.bler, 1e-3), "s--", color=line.get_color(), label=f"MCS {m}, TDL-C")
plt.ylim(1e-3, 1.2); plt.xlabel("SNR (dB)"); plt.ylabel("BLER"); plt.legend(); plt.show()"""),
("note", """With LDPC coding the block error rate drops from 1 to almost 0 within 1 to 2 dB: the typical **waterfall** of a strong code. **MCS 4** (QPSK, code rate 0.3) works from about −2 dB, and **MCS 15** (16QAM, rate 0.6) needs about 8 dB. The cost is throughput: MCS 15 carries about 4 times more bits. Over the **TDL-C fading channel** (dashed) both curves shift right by about 2 dB, the price of frequency-selective fading. The steps in the curves come from simulating only 4 to 8 blocks per point. Raise `n_blocks` for smooth curves."""),
])

notebook("09_system_level.ipynb", "System level with Propagon System",
"""Propagon System simulates whole networks: a 7-site hexagonal layout with wrap-around,
users, a proportional-fair scheduler and the ITU-R KPIs.

Docs: [Propagon System](https://propagon.github.io/system/)""", [
("code", """from propagon.system import Network, config1_bs_array, kpis, run_drops

net = Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, bandwidth=20e6, power_dbm=46.0)
arr = config1_bs_array(3.5e9)
for c in net.cells:
    c.antenna = arr
k = kpis(run_drops(net, n_drops=2, per_cell=4, seed=1, n_slots=200))
print(k.table())"""),
("note", """The network has 21 cells (7 sites × 3 sectors) with wrap-around, so cells at the edge also see interference from all sides. Two random drops give 168 users. With full-buffer traffic and proportional-fair scheduling in 20 MHz, a cell serves **48 Mbps**, an **average spectral efficiency of 2.42 bit/s/Hz per cell**. The **5th-percentile user**, the cell-edge user, gets 0.144 bit/s/Hz, about 2.9 Mbps. These are the KPIs ITU-R and 3GPP use to compare systems (Report ITU-R M.2410)."""),
("md", "## User throughput and SINR"),
("code", """fig, ax = plt.subplots(1, 2, figsize=(10, 4))
se = np.sort(k.user_throughput_bps / k.bandwidth_hz)
ax[0].plot(se, np.linspace(0, 1, se.size)); ax[0].set_xlabel("user spectral efficiency (bit/s/Hz)"); ax[0].set_ylabel("CDF")
sinr = np.sort(np.ravel(k.sinr_db))
ax[1].plot(sinr, np.linspace(0, 1, sinr.size)); ax[1].set_xlabel("SINR (dB)")
plt.tight_layout(); plt.show()
print(f"average SE {k.se_avg:.2f} bit/s/Hz per cell, 5 % user SE {k.se_user_p5:.3f} bit/s/Hz")"""),
("note", """**Left:** user spectral efficiency is spread widely. Most users get 0.3 to 1 bit/s/Hz, and a few near the base station get up to 2.5. Proportional fair gives everyone airtime, so even the weakest users are served. **Right:** the SINR runs from about −5 dB at the cell edge, where neighbouring cells interfere almost as strongly as the serving one, to 30 dB next to the mast. The gap between the two ends is what better antennas, interference coordination or more sites would have to close."""),
])


def build(run=False):
    OUT.mkdir(exist_ok=True)
    for name, (title, intro, cells, setup) in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}, "colab": {"provenance": []}}
        nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{badge(name)}\n\n{intro}\n\n"
                                             "*Propagon, the open-source channel simulator for 6G. "
                                             "Powered by JuliaSpace LLC.*"),
                    nbf.v4.new_code_cell(INSTALL), nbf.v4.new_code_cell(setup)]
        for kind, src in cells:
            if kind == "md":
                nb.cells.append(nbf.v4.new_markdown_cell(src))
            elif kind == "note":                       # analysis of the output above it
                nb.cells.append(nbf.v4.new_markdown_cell("> **What we see.** " + src.replace("\n", "\n> ")))
            else:
                c = nbf.v4.new_code_cell(src)
                if kind == "code-nosave":              # output depends on the machine
                    c.metadata["nosave"] = True
                nb.cells.append(c)
        for i, c in enumerate(nb.cells):
            c["id"] = f"c{i:02d}"
        if run:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=900, kernel_name=sys.argv[sys.argv.index("--kernel") + 1]
                           if "--kernel" in sys.argv else "python3",
                           resources={"metadata": {"path": "/tmp"}}).execute()
            nb.metadata.pop("widgets", None)
            nb.cells[1]["outputs"] = []           # pip noise
            for c in nb.cells:
                if c.metadata.pop("nosave", False):
                    c["outputs"] = []; c["execution_count"] = None
            nb.cells[1]["execution_count"] = None
        nbf.write(nb, OUT / name)
        print("wrote", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--kernel")
    ap.add_argument("--only")
    a = ap.parse_args()
    if a.only:
        NOTEBOOKS = {k: v for k, v in NOTEBOOKS.items() if a.only in k}
    build(a.run)
