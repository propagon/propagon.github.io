"""Demos of the page /sea/: a text message through the moving sea, very long waves down to a submarine, radio between ships."""
import base64
import math
import time

import numpy as np

from propagon import ocean


def _sig(x, n=3):
    return 0.0 if not x or not math.isfinite(x) else float(f"{x:.{n}g}")


def _sound(x, rate, low=8500.0, out=12000):
    """The tones moved down by ``low`` Hz, where people hear them well, as 16 bit samples in base64."""
    n = len(x) // 8 * 8
    spec, first, bins = np.fft.rfft(x[:n]), int(round(low * n / rate)), int(round(n * out / rate)) // 2 + 1
    y = np.fft.irfft(spec[first:first + bins], 2 * (bins - 1))
    return base64.b64encode((y / max(np.abs(y).max(), 1e-30) * 26000).astype("<i2").tobytes()).decode()


def message(text="All well.", place="cartagena", distance=1000.0, wind=5.0, power=1.0, speed=1.0):
    """Text from a submarine or vehicle to a ship: tones, every path over the real seabed, moving waves, noise, and the receiver."""
    t0 = time.perf_counter()
    p, modem = ocean.place(place), ocean.HoppingModem()
    first = float(p.depth(0))
    deep, ship = min(100.0, 0.5 * first), min(5.0, 0.3 * first)
    distance = min(float(distance), 0.95 * p.length)
    sea = p.sound(wind=float(wind))
    data = text.encode("utf-8")[:24] or b"?"
    paths = sea.paths(deep, ship, distance, most=16)
    if len(paths):                                                                       # those that matter
        loss = -20 * np.log10(np.abs(paths.gains(modem.fc, waves=False)[0]) + 1e-12)
        paths, loss = paths._pick(np.nonzero(loss < loss.min() + 40)[0]), loss[loss < loss.min() + 40]
    out = dict(place=p.name, distance=distance, source=round(deep, 1), receiver=round(ship, 1), sent=data.decode("utf-8", "replace"), paths=len(paths))
    if not len(paths):
        return out | dict(received="", errors=1.0, ms=round(1e3 * (time.perf_counter() - t0)))
    x = modem.send(data)
    y = paths.play(x, modem.rate, source_velocity=(float(speed), 0.0), seed=1) * 10 ** (ocean.source_level(float(power)) / 20) * math.sqrt(2)
    noise = ocean.noise_samples(len(y), modem.rate, wind=float(wind), ships=0.5, seed=2)
    stretch = float(speed) / sea.surface_speed
    got = modem.receive(y + noise, len(data), stretch=stretch)
    wrong = np.unpackbits(np.frombuffer(bytes(a ^ b for a, b in zip(got, data)), np.uint8)).mean()
    # picture of the tones: 64 bands over the time
    step, size = 480, 960
    count = min((len(y) - size) // step, 240)
    frames = np.stack([(y + noise)[i * step:i * step + size] for i in range(count)]) * np.hanning(size)
    power_ = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f = np.fft.rfftfreq(size, 1 / modem.rate)
    use = (f >= 9000) & (f <= 14000)
    db = 10 * np.log10(power_[:, use].reshape(count, -1) + 1e-30)
    top = np.percentile(db, 99.8)
    return out | dict(received=got.decode("utf-8", "replace"), errors=round(float(wrong), 3), light_s=round(float(paths.delay[0]), 3), seconds=round(len(x) / modem.rate, 1),
                      bits_per_second=round(modem.bits_per_second, 1), late=[round(float(v) * 1e3, 2) for v in paths.delay - paths.delay[0]],
                      level=[round(float(loss.min() - v), 1) for v in loss], loss=round(float(loss.min()), 1),
                      snr=round(float(ocean.SoundLink(paths, float(power), wind=float(wind)).snr_db(modem.fc, modem.bandwidth)), 1),
                      shift=round(modem.fc * stretch, 1), freq=np.round(f[use] / 1e3, 2).tolist(), times=np.round(np.arange(count) * step / modem.rate, 2).tolist(),
                      picture=np.round(np.maximum(db - top, -45)).astype(int).T.tolist(), rate=12000,
                      sent_sound=_sound(x, modem.rate), heard_sound=_sound(y + noise, modem.rate), ms=round(1e3 * (time.perf_counter() - t0)))


def listen(khz=20.0, km=5000.0, power=500.0, night=0, temperature=15.0, salinity=35.0, wire=22.5):
    """How strong a station on land is at sea, and how deep a wire behind a submarine still hears it: as strong as the noise in 200 Hz.

    Below 1 kHz the station is a ``wire`` in km with 300 A, and the limit is one bit per minute. The Baltic is nowhere deeper than about 450 m.
    """
    t0 = time.perf_counter()
    fc, slow, dark = float(khz) * 1e3, float(khz) < 1, bool(int(night))
    if slow:
        field, take, least = ocean.deep_wave(fc, float(km) * 1e3, 300.0, float(wire) * 1e3, night=dark), dict(bandwidth=1, length=300), -19.4
        depth = np.arange(0, 450.1 if float(salinity) < 20 else 600.1, 2.0)
    else:
        field, take, least = ocean.long_wave(fc, float(km) * 1e3, float(power) * 1e3, night=dark), dict(bandwidth=200), 0.0
        depth = np.arange(0, 100.1, 0.25)
    water = dict(temperature=float(temperature), salinity=float(salinity))
    rows = {h: ocean.listen_below(float(field), fc, depth, hours=h, **take, **water) for h in (50, 10)}
    ok = depth[rows[50] > least]
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), field=_sig(float(field) * 1e3), depth=depth.tolist(), slow=slow, least=least,
                usual=np.round(rows[50], 1).tolist(), stormy=np.round(rows[10], 1).tolist(), deepest=float(ok[-1]) if len(ok) else 0.0,
                skin=_sig(float(ocean.skin_depth(fc, float(ocean.conductivity(temperature, salinity))))),
                bits=_sig(60 * 1.4427 * 10 ** (float(rows[50][0]) / 10)))


def ships(ghz=10.0, sender=15.0, receiver=10.0, duct=0.0, wind=8.0):
    """Loss of radio over the sea from ship to ship, with and without damp air over the water."""
    t0 = time.perf_counter()
    fc, km = float(ghz) * 1e9, np.concatenate([np.linspace(1, 20, 39), np.linspace(21, 100, 80)])
    free = 20 * np.log10(4 * np.pi * km * 1e3 * fc / 299792458.0)
    out = {}
    for name, a in (("usual", 0.0), ("damp", float(duct))):
        if name == "damp" and a <= 0:
            continue
        sea = ocean.SeaRadio(fc, float(sender), wind=float(wind), air=a)
        out[name] = np.asarray(sea.loss_db(km * 1e3, float(receiver))).ravel()
    horizon = float(ocean.SeaRadio(fc, float(sender)).horizon + ocean.SeaRadio(fc, float(receiver)).horizon) / 1e3
    # 10 W, antennas of 6 dB, 1 MHz, noise figure 6 dB, 10 dB over the noise
    most = 40 + 12 - (-174 + 60 + 6) - 10
    reach = {k: float(km[v <= most][-1]) if (v <= most).any() else 0.0 for k, v in out.items()}
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), km=km.tolist(), free=np.round(free, 1).tolist(), horizon=round(horizon, 1), most=most, reach=reach,
                **{k: np.round(np.minimum(v, 300), 1).tolist() for k, v in out.items()})
