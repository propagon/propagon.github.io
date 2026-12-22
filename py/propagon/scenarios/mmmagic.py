"""Final channel model of the EU project mmMAGIC (deliverable D2.2, May 2017), 2-100 GHz.

``mmMAGIC-UMi`` (street canyon and open square; LOS, NLOS, and O2I for indoor
receivers) and ``mmMAGIC-Indoor`` (office and airport; LOS and NLOS). The
parameters are Table 4.2 (``data/mmmagic_tables.json``, extracted by
``tools/extract_mmmagic_tables.py``): few clusters, fitted to measurements and
ray tracing from 2 to 86 GHz.

What differs from TR 38.901:

* Path generation (Secs. 4.5.1-4.5.2): the direct path is path 1 of N, and delays
  and angles are scaled so that the spreads of every link equal the drawn values.
* Sub-paths (Sec. 4.5.3, ``subpath_method="mmmagic"``): each ray has its own
  exponential delay and a power that falls with it.
* Building penetration (Sec. 4.3.1): the 3GPP glass and concrete mix plus 20 dB
  times elevation / 90 deg, 5 dB for the azimuth, an indoor loss of 0.5-1.5 dB/m
  beyond a room of 2-4 m, and a lognormal spread of 4 + 0.08 f dB.

The polarization model of Sec. 4.5.4 is ``Simulation(polarization="geometric")``
and the ground reflection of Sec. 4.6.1 ``Simulation(ground_reflection=...)``.

Choices the report leaves open: the LOS probability is the one of TR 38.901 (as
the report says, UMi and mixed office); the mean cluster count 4.25 of indoor LOS
is rounded to 4;
the missing cluster delay spread of indoor NLOS is the 3.91 ns of TR 38.901; the
missing O2I zenith spread of departure is the UMi NLOS one; the elevation angle
is that of the straight line; the lognormal spread, fitted for traditional
buildings, is also used for thermally efficient ones.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from .tr38901 import LSP_NAMES, InH, LinkParams, Scenario, UMi, _corr

_T = None


def tables() -> dict:
    """The mmMAGIC D2.2 Table 4.2 values bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("mmmagic_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


def _ev(v, l1):
    return v[0] * l1 + v[1] if isinstance(v, list) else float(v)


def penetration_loss_db(fc, d_in, rng, elevation_deg=0.0, efficient=False) -> float:
    """Building penetration loss of D2.2 eqs. (4-2) to (4-4) in dB, ``fc`` in GHz."""
    b = 1.0 if efficient else 0.0
    l1 = 20 * b + (2 + b) * (1 + 0.1 * fc)
    l2 = 5 + 4 * fc
    wall = -10 * np.log10((0.3 * (1 - b) + 0.7 * b) * 10 ** (-l1 / 10)
                          + (0.7 * (1 - b) + 0.3 * b) * 10 ** (-l2 / 10))
    room, slope = rng.uniform(2.0, 4.0), rng.uniform(0.5, 1.5)
    inside = slope * max(0.0, float(d_in) - room)
    return float(wall + 20 * abs(elevation_deg) / 90 + 5.0 + inside
                 + (4 + 0.08 * fc) * rng.standard_normal())


class _MmMagic(Scenario):
    key = ""
    release = 14
    fc_min = 2.0
    fc_max_lsp = fc_max_pl = 100.0

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        t = tables()["states"]
        col = "O2I" if state == "O2I" else f"{self.key}-{state}"
        if col == "O2I" and self.key != "UMi":
            raise ValueError(f"{self.name} has no O2I parameters")
        s = t[col]
        l1 = float(np.log10(1 + fc))
        zsd = s if s["mu"]["ZSD"] is not None else t["UMi-NLOS"]
        mu, sg = {}, {}
        for n in LSP_NAMES:
            src = zsd if n == "ZSD" else s
            if n != "SF":
                mu[n] = -np.inf if src["mu"][n] is None else _ev(src["mu"][n], l1)
            sg[n] = 0.0 if src["sigma"][n] is None else max(_ev(src["sigma"][n], l1), 0.0)
        cd = {n: s["corr_dist"][n] for n in LSP_NAMES}
        cd = {n: 50.0 if v is None else max(_ev(v, l1), 1.0) for n, v in cd.items()}
        corr = {k.replace("-", "_").lower(): v for k, v in s["corr"].items() if v is not None}
        return LinkParams(
            state=state, mu=mu, sigma=sg, corr=_corr(**corr), corr_dist=cd, r_tau=s["r_tau"],
            xpr_mu=s["mu"]["XPR"], xpr_sigma=s["sigma"]["XPR"], n_clusters=int(s["n_clusters"]),
            n_rays=int(s["n_rays"]), c_ds=(s["c_ds_ns"] or 3.91) * 1e-9, c_asd=s["c_asd"],
            c_asa=s["c_asa"], c_zsa=s["c_zsa"], zeta=s["zeta"],
            extra=dict(matched=True, subpath_method="mmmagic", source="mmMAGIC D2.2"))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        t = tables()["states"]
        lg = np.log10(np.maximum(np.asarray(d3d, dtype=float), 1.0))

        def pl(state):
            a, b, c = t[f"{self.key}-{state}"]["pl"]
            return a * lg + b + c * np.log10(fc)
        nl = pl("NLOS")
        if self.key == "Indoor":
            nl = np.maximum(nl, pl("LOS"))
        sf = [t[f"{self.key}-{st}"]["sigma"]["SF"] for st in ("LOS", "NLOS")]
        return np.where(los, pl("LOS"), nl), np.where(los, *sf)


class MmMagicUMi(_MmMagic):
    """mmMAGIC urban micro, with outdoor-to-indoor (``Receiver(indoor=True)``;
    ``high_loss=True`` for thermally efficient buildings)."""

    name, key = "mmMAGIC-UMi", "UMi"
    h_bs_default = 10.0
    r_min_scatterer = 5.0
    o2i_sf_sigma = 7.0
    o2i_models = ("mmmagic",)
    los_probability = UMi.los_probability

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        return penetration_loss_db(fc, d2d_in, rng, elevation_deg,
                                   efficient=bool(rx is not None and rx.high_loss))


class MmMagicIndoor(_MmMagic):
    """mmMAGIC indoor (office and airport)."""

    name, key = "mmMAGIC-Indoor", "Indoor"
    h_bs_default = 3.0
    los_corr_dist = 10.0
    r_min_scatterer = 1.0
    indoor = True
    variant = "mixed"
    los_probability = InH.los_probability


SCENARIOS_MMMAGIC = {c.name: c for c in (MmMagicUMi, MmMagicIndoor)}
