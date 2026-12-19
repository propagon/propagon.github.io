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
("md", "## 2. Power delay profile\n`ch.coeff` holds the complex path coefficients and `ch.delays` the path delays."),
("code", """p = (np.abs(ch.coeff[0]) ** 2).mean(axis=(0, 1))          # power per path, first snapshot
p_db = 10 * np.log10(p / p.max())
plt.stem(ch.delays[0] * 1e9, p_db, bottom=-40)
plt.xlabel("delay (ns)"); plt.ylabel("relative power (dB)"); plt.title("Power delay profile")
plt.ylim(-40, 3); plt.show()"""),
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
("md", "## 4. Save the result\nThe channel is saved as a compressed NumPy file and loads back as a `Channel`."),
("code", """ch.save("channel.npz")
again = pg.Channel.load("channel.npz")
print(again.shape, np.allclose(again.coeff, ch.coeff))"""),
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
("md", "## 2. Path loss at 3.5 GHz\n`pathloss(d2d, d3d, h_bs, h_ut, fc_ghz, los)` returns the mean path loss and the shadowing standard deviation."),
("code", """h_bs = {"UMa": 25, "UMi": 10, "RMa": 35}
for name, hb in h_bs.items():
    sc = pg.get_scenario(name)
    for los, style in ((True, "-"), (False, "--")):
        pl = [sc.pathloss(x, np.hypot(x, hb - 1.5), hb, 1.5, 3.5, los=los)[0] for x in d]
        plt.plot(d, pl, style, label=f"{name} {'LOS' if los else 'NLOS'}")
plt.xscale("log"); plt.xlabel("2D distance (m)"); plt.ylabel("path loss (dB)")
plt.legend(ncol=2); plt.show()"""),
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
])

notebook("03_mobility_long_tracks.ipynb", "Mobility: long drives and segments",
"""Propagon keeps channels consistent as users move. A long drive is split into segments with
their own LOS state and clusters, and neighbouring segments cross-fade, so the channel passes
smoothly between LOS and NLOS.

Docs: [Long tracks and segments](https://propagon.github.io/docs/segments/) ·
[Concepts](https://propagon.github.io/docs/concepts/)""", [
("code", """sim = pg.Simulation("UMi", fc=3.5e9, seed=3)
bs = pg.Transmitter([0, 0, 10], pg.AntennaArray.omni())
ue = pg.Receiver(pg.Track.linear([-150, 30, 1.5], heading=0, distance=300, speed=10, spacing=0.25),
                 pg.AntennaArray.omni())
ch = sim.run(bs, ue)
print(len(ch.segments), "segments")
x = -150 + 0.25 * np.arange(ch.shape[0])
gain = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(axis=(1, 2, 3)))
plt.plot(x, gain, lw=1)
for s in ch.segments:
    if s["state"] == "LOS":
        plt.axvspan(x[s["start"]], x[min(s["stop"], len(x)) - 1], color="g", alpha=0.12)
plt.xlabel("position along the street (m)"); plt.ylabel("channel gain (dB)")
plt.title("Drive past a UMi small cell (green: LOS segments)"); plt.show()"""),
("md", "## Delay spread along the drive"),
("code", """ds = []
for k in range(0, ch.shape[0], 20):
    p = (np.abs(ch.coeff[k]) ** 2).sum(axis=(0, 1)); tau = ch.delays[k]
    m = (p * tau).sum() / p.sum()
    ds.append(np.sqrt((p * (tau - m) ** 2).sum() / p.sum()) * 1e9)
plt.plot(x[::20], ds); plt.xlabel("position (m)"); plt.ylabel("rms delay spread (ns)"); plt.show()"""),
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
("md", "## 1. Trace paths"),
("code", """rt = pg.RayTracer(scene, max_depth=2, diffraction=True, scattering=True, roughness=0.002)
tx = np.array([12.0, -20.0, 25.0])                       # a street-side small cell
rx = np.array([[40.0, 60.0, 1.5], [60.0, 40.0, 1.5], [40.0, -60.0, 1.5]])
paths = rt.trace(tx, rx, fc=28e9)
for i in range(len(rx)):
    print(f"RX {i}: {paths.n_paths[i]} paths, gain {paths.gain_db()[i]:.1f} dB, "
          f"delay spread {paths.delay_spread()[i] * 1e9:.0f} ns, LOS {paths.los()[i]}")"""),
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
("md", "## 3. From paths to a MIMO channel"),
("code", """bs = pg.AntennaArray(rows=4, cols=8, polarization="X", element="3gpp")
ch = paths.to_channel(tx_array=bs, rx_index=[0])[0]
H = ch.frequency_response(100e6, 64)
print("H shape (time, subcarrier, rx, tx):", H.shape)"""),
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
("md", "## Link level: NTN-TDL-C with the satellite Doppler shift"),
("code", """tdl = ntn.ntn_tdl("NTN-TDL-C", delay_spread=50e-9, fc=2e9, times=np.arange(0, 0.01, 1e-5),
                  ue_speed=3 / 3.6, elevation_deg=50, altitude_m=600e3, rng=1)
print("tap delays (ns):", np.round(tdl["delays"] * 1e9, 1))
print(f"satellite Doppler {tdl['doppler_sat'] / 1e3:.1f} kHz")"""),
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
("md", "## Save, and load into PyTorch\n`to_torch` returns a `TensorDataset` (complex arrays get a trailing real/imag axis). PyTorch is preinstalled on Colab."),
("code", """csi.save("csi.npz")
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
("md", "## User throughput and SINR"),
("code", """fig, ax = plt.subplots(1, 2, figsize=(10, 4))
se = np.sort(k.user_throughput_bps / k.bandwidth_hz)
ax[0].plot(se, np.linspace(0, 1, se.size)); ax[0].set_xlabel("user spectral efficiency (bit/s/Hz)"); ax[0].set_ylabel("CDF")
sinr = np.sort(np.ravel(k.sinr_db))
ax[1].plot(sinr, np.linspace(0, 1, sinr.size)); ax[1].set_xlabel("SINR (dB)")
plt.tight_layout(); plt.show()
print(f"average SE {k.se_avg:.2f} bit/s/Hz per cell, 5 % user SE {k.se_user_p5:.3f} bit/s/Hz")"""),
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
            nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
        for i, c in enumerate(nb.cells):
            c["id"] = f"c{i:02d}"
        if run:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=900, kernel_name=sys.argv[sys.argv.index("--kernel") + 1]
                           if "--kernel" in sys.argv else "python3",
                           resources={"metadata": {"path": "/tmp"}}).execute()
            nb.metadata.pop("widgets", None)
            nb.cells[1]["outputs"] = []           # pip noise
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
