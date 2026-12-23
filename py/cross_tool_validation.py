"""One city scenario end to end in Propagon Link, Sionna, NeoRadium and the MATLAB 5G Toolbox (4.0).

A generated city is ray traced once. Every tool gets the same path gains and delays, the same
transport blocks, precoders and noise samples, and does the rest with its own code: transport
channel, scrambling, modulation, DM-RS, resource mapping, OFDM, channel response, LMMSE
equalizer, demapper and LDPC decoder. Because the noise is the same sample by sample, two tools
can be compared block by block, and small differences show up with few blocks.

Each tool runs where it is installed, next to Propagon, and writes its results to a folder::

    python tools/cross_tool_validation.py case      --dir out        # needs scipy
    python tools/cross_tool_validation.py propagon  --dir out
    python tools/cross_tool_validation.py sionna    --dir out        # environment with Sionna
    python tools/cross_tool_validation.py neoradium --dir out        # environment with NeoRadium
    matlab -batch "addpath tools; cross_tool_matlab('out')"          # 5G Toolbox
    python tools/cross_tool_validation.py report    --dir out --out docs/cross-tool.json

``report`` compares whatever is there and exits with an error if a limit is broken; ``--need``
names the tools that must be there. ``.github/workflows/cross-tool.yml`` runs all of this.
NeoRadium has a licence of its own that limits its use: check it before you install it.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

FC, N_RB, SCS, RNTI, CELL, N_ITER = 3.5e9, 24, 30, 17, 42, 20
BASE_STATION = np.array([-42.0, -42.0, 10.0])
#: name, MCS index (TS 38.214 Table 5.1.3.1-1), layers, SNR per receive antenna (dB)
LINKS = [
    dict(name="QPSK, 1 layer", mcs=4, layers=1, snr=[-6, -5.5, -5, -4.5, -4, -3.5, -3]),
    dict(name="16QAM, 2 layers", mcs=13, layers=2, snr=[5, 6, 7, 8, 9]),
    dict(name="64QAM, 1 layer", mcs=20, layers=1, snr=[8.5, 9, 9.5, 10, 10.5, 11]),
]
SAVED = 4                              # transport blocks per link whose coded bits and grids are kept
#: limits of the report
LIMITS = dict(grid=1e-5, waveform=1e-5, channel=1e-9, channel_neoradium=1e-3, snr_db=0.1)
#: Where a tool differs, and why. The comparison allows for these and the report lists them.
NOTES = dict(
    sionna=["Its 3 dB power boost of the DM-RS is rounded to a factor sqrt(2); the comparison uses 10^(3/20).",
            "Its LDPC decoder always runs all iterations, where Propagon and MATLAB stop as soon as all parity checks hold. A block "
            "can be right at that point and wrong again after the last iteration."],
    matlab=["nrEqualizeMMSE returns symbols that are scaled down by the MMSE bias and nrPDSCHDecode does not undo it, which costs "
            "block errors with 16QAM and above. The comparison divides the bias out and also lists the result without that."],
    neoradium=["It always adds a 24-bit CRC to a transport block; TS 38.212 Section 7.2.1 has 16 bits for blocks of 3,824 bits or less.",
               "Two shifts of its LDPC base graph 1 (row 6, column 0) are 15 and 16 where TS 38.212 Table 5.3.2-2 has 158 and 80, which "
               "changes some parity bits with the lifting sizes 7 * 2^j and 9 * 2^j.",
               "Its equalizer output keeps the MMSE bias, as in MATLAB, and is treated in the same way.",
               "Its channel model delays the paths with an interpolation filter. The comparison uses a long one (filterLen=64, "
               "delayQuantSize=4096), which leaves an error of about 10^-4 in the channel."])
#: (tool, link index, check) that these differences break: QPSK by the CRC, 64QAM by the shifts (lifting size 288)
KNOWN = {("neoradium", i, k) for i in (0, 2) for k in ("coded_bits_equal", "grid_error", "waveform_error")}
MOD = {2: "qpsk", 4: "16qam", 6: "64qam"}
#: Propagon's decoders: its default, layered belief propagation; the flooding one of Sionna and MATLAB; NeoRadium's min-sum
DECODERS = dict(ok=dict(algorithm="bp"), okfl=dict(algorithm="bp", schedule="flooding"), okms=dict(algorithm="nms", alpha=0.75))


# --------------------------------------------------------------------------------------- the case
def link_setup(link):
    import propagon.link as L
    from propagon.link.sch import mcs
    carrier = L.Carrier(n_rb=N_RB, scs_khz=SCS)
    qm, rate = mcs(link["mcs"])
    ch = L.SharedChannel(ports=tuple(range(link["layers"])), rnti=RNTI, n_id=CELL,
                         dmrs=L.DMRSConfig(additional_position=1, cdm_groups_without_data=2))
    sg = L.slot_grid(carrier, ch, cell_id=CELL)
    return carrier, sg, qm, rate, sg.tbs(qm, rate)


def draw_case(users=20, slots=12, seed=4):
    """Trace the city and draw transport blocks and noise. Channel ``a`` is
    (links, users, symbols, rx, tx, paths), scaled to unit received power per antenna."""
    import propagon as pg
    import propagon.link as L
    from propagon.link.channel import channel_times, frequency_channel
    carrier = L.Carrier(n_rb=N_RB, scs_khz=SCS)
    times = channel_times(carrier)
    scene = pg.city_grid(3, 3, seed=2)
    rng = np.random.default_rng(seed)
    rx = np.c_[rng.uniform(-110, 110, (400, 2)), np.full(400, 1.5)]
    rx = rx[scene.inside(rx) < 0]
    heading = rng.uniform(0, 2 * np.pi, len(rx))
    velocity = 10 * np.c_[np.cos(heading), np.sin(heading), 0 * heading]
    paths = pg.RayTracer(scene, max_depth=2).trace(BASE_STATION, rx, FC, rx_velocity=velocity)
    los = np.array([bool((paths.kind[i][paths.valid[i]] == 0).any()) for i in range(len(rx))])
    n = paths.valid.sum(1)
    pick = np.r_[np.flatnonzero(los & (n > 2))[:users // 2], np.flatnonzero(~los & (n > 2))[:users - users // 2]]
    channels = paths.to_channel(pg.AntennaArray(rows=2, cols=2, polarization="X"),
                                pg.AntennaArray(rows=1, cols=1, polarization="X"), rx_index=pick, times=times)
    P = max(c.n_paths for c in channels)
    U, V = channels[0].coeff.shape[1:3]
    a = np.zeros((len(LINKS), users, len(times), U, V, P), complex)
    tau = np.zeros((users, P))
    case = dict(times=times, los=los[pick], positions=rx[pick], a=a, tau=tau, user=np.repeat(np.arange(users), slots))
    for u, c in enumerate(channels):
        c.delays = np.repeat(c.delays[:1] - c.delays[0].min(), len(times), axis=0)
        tau[u, :c.n_paths] = c.delays[0]
        H = frequency_channel(c, carrier)                                       # (symbol, subcarrier, rx, tx)
        _, _, vh = np.linalg.svd(np.einsum("skrt,skrv->tv", H.conj(), H).T.conj())
        for i, link in enumerate(LINKS):
            W = vh[:link["layers"]].conj().T / np.sqrt(link["layers"])          # wideband precoder, total power 1
            case.setdefault(f"W{i}", np.zeros((users,) + W.shape, complex))[u] = W
            g = np.sqrt(np.mean(np.sum(np.abs(H @ W) ** 2, axis=-1)))
            a[i, u, ..., :c.n_paths] = c.coeff / g
    blocks = users * slots
    for i, link in enumerate(LINKS):
        case[f"tb{i}"] = rng.integers(0, 2, (blocks, link_setup(link)[-1]), dtype=np.int8)
    case["noise"] = (rng.standard_normal((blocks, U, carrier.n_sc, 14, 2)) @ [1, 1j]).astype(np.complex64) / np.sqrt(2)
    return case


def make_case(folder, **kw):
    """Write the case for every tool: ``case.npz`` for Python, MAT-files for MATLAB."""
    from propagon import interop
    from scipy.io import savemat
    case = draw_case(**kw)
    users, P = case["tau"].shape
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "case.npz", **case)
    for i in range(len(LINKS)):
        for u in range(users):
            c, there = channel_of(case, i, u), np.abs(case["a"][i, u]).max((0, 1, 2)) > 0     # drop the padding
            c.coeff, c.delays = c.coeff[..., there], c.delays[:, there]
            interop.save_matlab_channel(folder / f"channel_{i + 1}_{u + 1}.mat", c)
    links = [dict(mcs=l["mcs"], layers=l["layers"], snr=np.array(l["snr"], float), qm=link_setup(l)[2],
                  rate=float(link_setup(l)[3]), W=case[f"W{i}"], tb=case[f"tb{i}"]) for i, l in enumerate(LINKS)]
    savemat(folder / "case.mat", dict(noise=case["noise"], user=case["user"] + 1.0, links=links, times=case["times"], nRB=N_RB,
                                      scs=SCS, rnti=RNTI, cell=CELL, iterations=N_ITER, saved=SAVED))
    print(f"{users} users ({int(case['los'].sum())} with line of sight), up to {P} paths, {len(case['user'])} blocks per link and SNR")


def load(folder):
    return np.load(folder / "case.npz")


def channel_of(case, i, u):
    """The channel of user ``u`` as a Propagon ``Channel``."""
    import propagon as pg
    a, tau = case["a"][i, u], case["tau"][u]
    return pg.Channel(a.copy(), np.repeat(tau[None], len(a), axis=0), FC, case["times"].copy(),
                      np.repeat(case["positions"][u][None], len(a), axis=0), BASE_STATION, "O2O", bool(case["los"][u]), np.zeros(len(a)), {})


def reference(case, i, u):
    """Frequency response (symbol, subcarrier, rx, tx) written out from the definition."""
    f = (np.arange(12 * N_RB) - 6 * N_RB) * SCS * 1e3
    return np.einsum("srtp,pk->skrt", case["a"][i, u], np.exp(-2j * np.pi * case["tau"][u][:, None] * f))


def save(folder, tool, version, i, start, **res):
    np.savez_compressed(folder / f"result_{tool}_{i + 1}.npz", version=version, seconds=time.time() - start, **res)
    bler = {k: np.round(1 - v.mean(1), 3).tolist() for k, v in res.items() if k.startswith("ok")}
    print(tool, version, LINKS[i]["name"], bler, f"{time.time() - start:.0f} s", flush=True)


# --------------------------------------------------------------------------------------- the tools
def transmit(case, i, snr, blocks):
    """Send transport blocks over link ``i`` with Propagon: coded bits, grids (block, layer, subcarrier,
    symbol), channels (user, symbol, subcarrier, rx, tx) and LLRs (SNR, block, bit)."""
    import propagon.link as L
    from propagon.link.channel import frequency_channel
    from propagon.link.detection import detect, layer_map
    from propagon.link.sch import sch_encode
    from propagon.link.sequences import descramble, scramble, scrambling_cinit
    carrier, sg, qm, rate, _ = link_setup(LINKS[i])
    v = LINKS[i]["layers"]
    G, cinit = sg.n_data_re * qm * v, scrambling_cinit(RNTI, CELL)
    H = np.array([frequency_channel(channel_of(case, i, u), carrier) for u in range(case["a"].shape[1])])
    bits = sch_encode(case[f"tb{i}"][blocks], rate, G, qm, v)
    llr, grids = np.empty((len(snr), len(blocks), G), np.float32), []
    for k, b in enumerate(blocks):
        u = case["user"][b]
        grids.append(sg.map(layer_map(L.modulate(scramble(bits[k], cinit), MOD[qm]), v)))
        Heff = H[u] @ case[f"W{i}"][u]
        y0 = np.einsum("skrv,vks->rks", Heff, grids[-1])
        He = sg.extract_channel(Heff)
        for j, s in enumerate(snr):
            n0 = 10 ** (-s / 10)
            y = sg.extract(y0 + np.sqrt(n0) * case["noise"][b]).T
            llr[j, k] = descramble(detect(y, He, n0, MOD[qm], "mmse", demapper="maxlog").reshape(-1), cinit)
    return bits, np.array(grids), H, llr


def received(case, i, llr, blocks, **decoder):
    """Decode with Propagon: (SNR, block), True where the transport block arrived."""
    from propagon.link.sch import sch_decode
    _, _, qm, rate, tbs = link_setup(LINKS[i])
    r = sch_decode(llr, tbs, rate, qm, LINKS[i]["layers"], max_iter=N_ITER, **decoder)
    return r.tb_ok & (r.bits == case[f"tb{i}"][blocks]).all(-1)


def run_propagon(folder, links):
    import propagon as pg
    import propagon.link as L
    case = load(folder)
    blocks = np.arange(len(case["user"]))
    for i in links:
        link, t0 = LINKS[i], time.time()
        bits, grids, H, llr = transmit(case, i, link["snr"], blocks)
        save(folder, "propagon", pg.__version__, i, t0, bits=bits[:SAVED], grid=grids[:SAVED], H=H,
             wave=np.array([L.ofdm_modulate(g, link_setup(link)[0]) for g in grids[:SAVED]]),
             **{k: received(case, i, llr, blocks, **DECODERS[k]) for k in DECODERS})


def run_sionna(folder, links):
    from importlib.metadata import version

    import torch
    from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
    from sionna.phy.mapping import Demapper
    from sionna.phy.mimo import lmmse_equalizer
    from sionna.phy.nr import CarrierConfig, LayerDemapper, PUSCHConfig, PUSCHTransmitter, TBConfig, TBDecoder
    case = load(folder)
    kw = dict(precision="double", device="cpu")
    for i in links:
        link, t0 = LINKS[i], time.time()
        v, W, tb = link["layers"], torch.tensor(case[f"W{i}"]), torch.tensor(case[f"tb{i}"], dtype=torch.float64)
        # A PUSCH without transform precoding has the bits and grid of a PDSCH with the same settings
        cfg = PUSCHConfig(carrier_config=CarrierConfig(n_cell_id=CELL, subcarrier_spacing=SCS, n_size_grid=N_RB), n_rnti=RNTI,
                          num_layers=v, num_antenna_ports=v,
                          tb_config=TBConfig(channel_type="PUSCH", mcs_index=link["mcs"], mcs_table=1, n_id=CELL))
        cfg.dmrs.additional_position = 1
        cfg.dmrs.num_cdm_groups_without_data = 2
        cfg.dmrs.dmrs_port_set = list(range(v))
        tx = PUSCHTransmitter(cfg, return_bits=False, **kw)
        x = tx(tb[:, None])[:, 0]                                                # (block, layer, symbol, subcarrier)
        x[:, :, cfg.dmrs_symbol_indices] *= 10 ** (3 / 20) / np.sqrt(2)          # its 3 dB DM-RS boost is rounded to sqrt(2)
        a = torch.tensor(np.moveaxis(case["a"][i], 1, -1))[:, None, :, None]     # (user, 1, rx, 1, tx, path, symbol)
        f = subcarrier_frequencies(12 * N_RB, SCS * 1e3, **kw)
        H = cir_to_ofdm_channel(f, a, torch.tensor(case["tau"])[:, None, None])[:, 0, :, 0]   # (user, rx, tx, symbol, sc)
        Heff = torch.einsum("urtsk,utv->uskrv", H, W)[torch.tensor(case["user"])]
        y0 = torch.einsum("bskrv,bvsk->bskr", Heff, x)
        noise = torch.tensor(case["noise"].astype(complex)).permute(0, 3, 2, 1)
        mask = torch.ones(14, dtype=torch.bool)
        mask[cfg.dmrs_symbol_indices] = False
        demap, dec = Demapper("maxlog", "qam", cfg.tb.num_bits_per_symbol, **kw), TBDecoder(tx._tb_encoder, N_ITER, "boxplus", precision="single")
        layers, ok = LayerDemapper(tx._layer_mapper, cfg.tb.num_bits_per_symbol, **kw), []
        for snr in link["snr"]:
            n0 = 10 ** (-snr / 10)
            y, h = (y0 + n0 ** 0.5 * noise)[:, mask].flatten(1, 2), Heff[:, mask].flatten(1, 2)
            xh, no = lmmse_equalizer(y, h, n0 * torch.eye(y.shape[-1], dtype=y.dtype).expand(y.shape + y.shape[-1:]), precision="double")
            llr = layers(demap(xh.transpose(1, 2), no.transpose(1, 2)))
            hat, good = dec(llr[:, None].float())
            ok.append(((hat[:, 0] == tb).all(-1) & good.reshape(-1)).numpy())
        bits = tx._tb_encoder(tb[:SAVED, None])[:, 0].numpy().astype(np.int8)
        from propagon.link.sequences import scramble, scrambling_cinit
        save(folder, "sionna", version("sionna"), i, t0, ok=np.array(ok),
             grid=x[:SAVED].permute(0, 1, 3, 2).numpy(), H=H.permute(0, 3, 4, 1, 2).numpy(),
             bits=np.array([scramble(b, scrambling_cinit(RNTI, CELL)) for b in bits]))          # its bits are scrambled


def run_neoradium(folder, links):
    from importlib.metadata import version

    import neoradium as nr
    from neoradium.ldpccodec import LdpcCodec
    from propagon import interop
    case = load(folder)
    for i in links:
        link, t0 = LINKS[i], time.time()
        _, _, qm, rate, tbs = link_setup(link)
        bwp = nr.Carrier(startRb=0, numRbs=N_RB, spacing=SCS, cellId=CELL).curBwp
        pdsch = nr.PDSCH(bwp, numLayers=link["layers"], modulation=MOD[qm].upper(), rnti=RNTI, nID=CELL)
        pdsch.setDMRS(prgSize=0, configType=1, additionalPos=1, numCdmGroupsWithoutData=2)
        size = pdsch.getTxBlockSize(float(rate), xOverhead=0)                    # its default adds overhead by itself
        codec = LdpcCodec([MOD[qm].upper()], float(rate), size, link["layers"], N_ITER, 0)
        H = []
        for u in range(case["a"].shape[1]):
            c = channel_of(case, i, u)
            m = interop.neoradium_channel(c, bwp, normalizeGains=False, normalizeOutput=False, filterLen=64, delayQuantSize=4096)
            c.times[:] = m.chanGainSamples[:len(c.times)] / m.sampleRate         # its gains are per symbol, as ours
            m.restart()                                                          # it keeps the gains of the slot it is in
            h = m.getChannelMatrix()
            f = (np.arange(12 * N_RB) - 6 * N_RB) * SCS * 1e3                    # without its timing offset
            H.append(h * np.exp(-2j * np.pi * f * (m.chanOffset - m.filterDelay) / m.sampleRate)[:, None, None])
        ok = np.zeros((len(link["snr"]), len(case[f"tb{i}"])), bool)
        okun = ok.copy()
        bits, grids, waves = [], [], []
        for b, tb in enumerate(case[f"tb{i}"]):
            u = case["user"][b]
            pdsch.initGrid()
            coded = codec.encode([tb], pdsch.getBitCapacity())
            pdsch.setPdschData(coded)
            grid = pdsch.grid
            if b < SAVED:
                bits.append(np.asarray(coded[0]).ravel())
                grids.append(grid.grid.transpose(0, 2, 1))
                waves.append(grid.ofdmModulate(windowing="NONE").waveform)
            Heff = H[u] @ case[f"W{i}"][u]
            rx = nr.Grid(bwp, case["a"].shape[3])
            y0 = np.einsum("skrv,vsk->rsk", Heff, grid.grid)
            rx.reTypeObjIds = np.stack([grid.reTypeObjIds[0]] * y0.shape[0])
            for j, snr in enumerate(link["snr"]):
                n0 = 10 ** (-snr / 10)
                rx.grid = y0 + np.sqrt(n0) * case["noise"][b].transpose(0, 2, 1)
                eq, scale = pdsch.equalize(rx, Heff, n0)
                out, errors = codec.decode(pdsch.getLLRs(eq, scale))[:2]
                ok[j, b] = np.array_equal(np.asarray(out[0]).ravel(), tb)
                # Its MMSE output is mu * x + noise, demapped as if mu were 1; once more with mu divided out
                mu = 1 - n0 / scale
                eq.grid = eq.grid / mu
                out, errors = codec.decode(pdsch.getLLRs(eq, scale * mu))[:2]
                okun[j, b] = np.array_equal(np.asarray(out[0]).ravel(), tb)
        save(folder, "neoradium", version("neoradium"), i, t0, ok=ok, okun=okun, bits=np.array(bits),
             grid=np.array(grids), wave=np.array(waves), H=np.array(H))


# --------------------------------------------------------------------------------------- the report
def result(folder, tool, i):
    """The arrays of one tool and link, or None. MATLAB writes a MAT-file."""
    f = folder / f"result_{tool}_{i + 1}.npz"
    if f.exists():
        return dict(np.load(f))
    f = f.with_suffix(".mat")
    if not f.exists():
        return None
    from scipy.io import loadmat
    d = {k: v for k, v in loadmat(f).items() if not k.startswith("_")}
    d["ok"], d["version"] = d["ok"].astype(bool), str(np.ravel(d["version"])[0])
    return d


def snr_at(snr, bler, target=0.1):
    """SNR (dB) where the block error rate falls to ``target``, linear in dB and log error rate."""
    y = np.log10(np.maximum(bler, 1e-4))
    k = np.flatnonzero((y[:-1] >= np.log10(target)) & (y[1:] < np.log10(target)))
    if not len(k):
        return None
    k = k[-1]
    return float(snr[k] + (snr[k + 1] - snr[k]) * (y[k] - np.log10(target)) / (y[k] - y[k + 1]))


def relative(x, ref, scale=False):
    """Largest error relative to the largest value; ``scale`` first removes a common real factor."""
    x = x / (np.sum((x * ref.conj()).real) / np.sum(np.abs(ref) ** 2)) if scale else x
    return float(np.abs(x - ref).max() / np.abs(ref).max())


def waveform_error(x, ref):
    """``x`` may use a larger FFT (NeoRadium: 1024 points): every n-th sample is then the same signal."""
    return relative(x[..., ::x.shape[-1] // ref.shape[-1]], ref, True)


def report(folder, out, need):
    case, broken, gone = load(folder), [], []
    names = dict(propagon="Propagon Link", sionna="Sionna", neoradium="NeoRadium", matlab="MATLAB 5G Toolbox")
    curve = lambda ok: np.round(1 - ok.mean(1), 4).tolist()                     # noqa: E731
    blocks = lambda ok: [np.packbits(o).tobytes().hex() for o in ok]            # noqa: E731
    doc = dict(date=datetime.date.today().isoformat(),
               about=dict(blocks="for every SNR one bit per block, 1 = received, as a hexadecimal number",
                          coded_bits_sha256=f"SHA-256 of the coded bits of the first {SAVED} blocks before scrambling, 8 per byte"),
               scenario=dict(users=int(case["a"].shape[1]), line_of_sight=int(case["los"].sum()), paths=int(case["a"].shape[-1]),
                             carrier_ghz=FC / 1e9, resource_blocks=N_RB, subcarrier_spacing_khz=SCS, tx_antennas=int(case["a"].shape[4]),
                             rx_antennas=int(case["a"].shape[3]), speed_kmh=36, blocks_per_point=len(case["user"]),
                             decoder_iterations=N_ITER), limits=LIMITS, tools={}, links=[])
    for i, link in enumerate(LINKS):
        qm, rate, tbs = link_setup(link)[2:]
        row = dict(name=link["name"], mcs=link["mcs"], rate=round(float(rate), 4), transport_block=tbs, snr_db=link["snr"], results={})
        ours = result(folder, "propagon", i)
        ref = np.array([reference(case, i, u) for u in range(case["a"].shape[1])])
        for tool in names:
            r = result(folder, tool, i)
            if r is None:
                if tool in need or tool == "propagon":
                    broken.append(f"{tool}, {link['name']}: no result")
                continue
            doc["tools"][tool] = dict(name=names[tool], version=str(r["version"]), notes=NOTES.get(tool, []))
            unbiased = "okun" in r                                              # decoded once more without the equalizer bias
            good = r["okun" if unbiased else "ok"].astype(bool)
            bler = 1 - good.mean(1)
            e = dict(channel_error=relative(r["H"], ref), coded_bits_sha256=hashlib.sha256(np.packbits(r["bits"].astype(np.uint8))).hexdigest(),
                     blocks=blocks(good), bler=curve(good), snr_at_10_percent=snr_at(link["snr"], bler))
            limit = LIMITS["channel_neoradium" if tool == "neoradium" else "channel"]
            checks = [("channel_error", e["channel_error"] <= limit)]
            if tool != "propagon":
                # The same decoder in both: NeoRadium has normalized min-sum, layered; the others flooding belief propagation
                same = ours["okms" if tool == "neoradium" else "okfl"]
                a, b = e["snr_at_10_percent"], snr_at(link["snr"], 1 - same.mean(1))
                e.update(coded_bits_equal=bool(np.array_equal(r["bits"], ours["bits"])), grid_error=relative(r["grid"], ours["grid"]),
                         waveform_error=waveform_error(r["wave"], ours["wave"]) if "wave" in r else None,
                         decoder="layered normalized min-sum" if tool == "neoradium" else "flooding belief propagation",
                         snr_difference_db=None if None in (a, b) else round(a - b, 3),
                         same_decision_percent=round(100 * float((good == same).mean()), 2))
                if unbiased:
                    e.update(bler_as_shipped=curve(r["ok"]), snr_at_10_percent_as_shipped=snr_at(link["snr"], 1 - r["ok"].mean(1)))
                checks += [("coded_bits_equal", e["coded_bits_equal"]), ("grid_error", e["grid_error"] <= LIMITS["grid"]),
                           ("waveform_error", e["waveform_error"] is None or e["waveform_error"] <= LIMITS["waveform"]),
                           ("snr_difference_db", e["snr_difference_db"] is not None and abs(e["snr_difference_db"]) <= LIMITS["snr_db"])]
            else:
                for k, o in (("flooding", "okfl"), ("min_sum", "okms")):
                    e.update({f"blocks_{k}": blocks(r[o]), f"bler_{k}": curve(r[o]), f"snr_at_10_percent_{k}": snr_at(link["snr"], 1 - r[o].mean(1))})
            e["known_differences"] = [k for k, ok in checks if not ok and (tool, i, k) in KNOWN]
            broken += [f"{tool}, {link['name']}: {k} = {e[k]}" for k, ok in checks if not ok and (tool, i, k) not in KNOWN]
            gone += [f"{tool}, {link['name']}: {k}" for k, ok in checks if ok and (tool, i, k) in KNOWN]
            e = {k: float(f"{v:.3g}") if isinstance(v, float) and k.endswith("_error") else round(v, 3) if isinstance(v, float) else v
                 for k, v in e.items()}
            row["results"][tool] = e
        doc["links"].append(row)
    doc["passed"] = not broken
    for row in doc["links"]:
        print(f"\n{row['name']} (MCS {row['mcs']}, {row['transport_block']} bits)")
        for tool, e in row["results"].items():
            print(f"  {names[tool]:18s}", {k: v for k, v in e.items() if not k.startswith(("bler", "blocks", "coded_bits_sha"))})
    if out:
        out.write_text(json.dumps(doc, indent=1) + "\n")
    if gone:                                                                    # a new version of a tool may have fixed them
        print("\nKnown differences that are gone (update NOTES and KNOWN):\n  " + "\n  ".join(gone))
    print("\n" + ("BROKEN:\n  " + "\n  ".join(broken) if broken else f"All limits kept: {', '.join(doc['tools'])}"))
    return 1 if broken else 0


# --------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["case", "propagon", "sionna", "neoradium", "report"])
    ap.add_argument("--dir", type=Path, default=Path("cross-tool"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--need", nargs="*", default=[])
    ap.add_argument("--links", type=int, nargs="*", default=[1, 2, 3], help="links to run, from 1")
    ap.add_argument("--slots", type=int, default=12, help="blocks per user, link and SNR (case)")
    o = ap.parse_args()
    if o.step == "case":
        make_case(o.dir, slots=o.slots)
    elif o.step == "report":
        sys.exit(report(o.dir, o.out, o.need))
    else:
        {"propagon": run_propagon, "sionna": run_sionna, "neoradium": run_neoradium}[o.step](o.dir, [i - 1 for i in o.links])


if __name__ == "__main__":
    main()
