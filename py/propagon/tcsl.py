"""Measurement-based statistical channel model with time clusters and spatial
lobes (TCSL), 0.5-150 GHz.

The temporal and spatial structure of the channel is drawn separately, as in
the published measurement-based models of the 2015-2025 literature:

* **time clusters** - groups of multipath components that arrive close in
  time, possibly from different directions;
* **spatial lobes** - main directions of departure and arrival, possibly
  carrying energy over hundreds of nanoseconds.

Every subpath belongs to one time cluster and is assigned at random to one
departure lobe and one arrival lobe. Omnidirectional power comes from a
close-in (CI, 1 m free-space reference) path-loss model.

Sources (parameters are read from the papers' tables and kept, with the
citation, in ``data/tcsl_params.json``):

* outdoor urban microcell (UMi) step procedure and parameters at 28 and 73
  GHz: Samimi and Rappaport, arXiv:1510.03081 (Steps 1-12, Tables I-II);
* indoor office (InH) procedure and parameters at 28 and 140 GHz: Ju, Xing,
  Kanhere and Rappaport, arXiv:2103.17127 (Tables IV-V);
* omnidirectional CI path loss at 6.75, 16.95, 28, 73 and 142 GHz for UMi
  (arXiv:2410.17539 Table III) and InH (arXiv:2405.01358 Table III);
* urban and rural macro cells (UMa, RMa) and factories (InF): arXiv:2305.01828
  Tables 1-3, UMa path loss from 2 GHz (arXiv:1603.04404 Table III) and rural path loss
  with the base station height (arXiv:1703.10300);
* moving users (:meth:`TCSLModel.channel`) and loss into buildings:
  arXiv:1908.09762 Sec. III.

Frequency handling (Propagon's choices, documented in ``docs/model.md``):
path-loss exponent and shadow-fading deviation are interpolated linearly in
log-frequency between the measured bands and held constant outside 6.75-142
GHz (with an :class:`ExtrapolationWarning` below 6.75 GHz or above 150 GHz).
Temporal and spatial parameters come from the nearest measured band in
log-frequency (UMi: 28 or 73 GHz; InH: 28 or 140 GHz). Atmospheric absorption
(ITU-R P.676, :mod:`propagon.absorption`) is added when ``atmosphere=True``.

Propagon extensions, not in the papers: lobe azimuths are referenced to the
LOS bearing of the link, the LOS subpath is put on the exact LOS direction
(``align_los``), and the result is a :class:`~propagon.raytrace.Paths` object
so that antenna arrays, MIMO channels, blockage and coverage tools apply.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

from .geometry import wavelength

C = 299_792_458.0
KIND_STATISTICAL = 6


class ExtrapolationWarning(UserWarning):
    """Frequency outside the measured range of the parameter tables."""


def _load():
    with resources.files("propagon.data").joinpath("tcsl_params.json").open() as f:
        return json.load(f)


_DATA = None


def tables() -> dict:
    """The parameter tables with their sources (``_sources``)."""
    global _DATA
    if _DATA is None:
        _DATA = _load()
    return _DATA


def _interp_logf(f_ghz, fs, vals):
    lf = np.log10(np.clip(f_ghz, fs[0], fs[-1]))
    return float(np.interp(lf, np.log10(fs), vals))


def ci_path_loss(d, fc, scenario="UMi", los=True, shadow=True, rng=None, h_bs: float = 35.0):
    """Omnidirectional close-in path loss (dB), 1 m free-space reference:
    ``PL = 20 log10(4 pi / lambda) + 10 n log10(d) + X_sigma``.

    ``n`` and ``sigma`` are interpolated in log-frequency from the measured
    bands (6.75-142 GHz; UMa 2-142 GHz, RMa 73 GHz, InF 142 GHz). In RMa the exponent
    falls with the base station height ``h_bs`` (m, 10-150). Returns ``(pl_db, n, sigma)``."""
    t = tables()["pathloss"][scenario]
    f = fc / 1e9
    st = "LOS" if los else "NLOS"
    if f < 0.5 or f > 150:
        warnings.warn(f"{f:g} GHz is outside 0.5-150 GHz", ExtrapolationWarning, stacklevel=2)
    elif f < t["f_ghz"][0] and len(t["f_ghz"]) > 1:
        warnings.warn(f"{f:g} GHz is below the lowest measured band ({t['f_ghz'][0]} GHz): "
                      "path-loss exponent held at that band", ExtrapolationWarning, stacklevel=2)
    if t.get("form") == "CIH":               # arXiv:1703.10300 eqs. (15)-(16)
        if not 10.0 <= h_bs <= 150.0:
            raise ValueError("the rural path loss holds for base stations 10 to 150 m high")
        n, s = t[st]["n"] * (1 - t[st]["slope"] * (h_bs - t["h_ref"]) / t["h_ref"]), t[st]["sigma"]
    else:
        n = _interp_logf(f, t["f_ghz"], t[st]["n"])
        s = _interp_logf(f, t["f_ghz"], t[st]["sigma"])
    d = np.maximum(np.asarray(d, float), 1.0)
    pl = 20 * np.log10(4 * np.pi / wavelength(fc)) + 10 * n * np.log10(d)
    if shadow:
        rng = np.random.default_rng(rng)
        pl = pl + s * rng.standard_normal(np.shape(d))
    return pl, n, s


def o2i_loss_db(fc, building: str = "low", shadow: bool = False, rng=None):
    """Loss into a building (dB): ``10 log10(A + B f^2)`` with ``f`` in GHz, for
    ``building`` ``"low"`` (standard glass, wood: A = 5, B = 0.03, 4 dB deviation) or
    ``"high"`` (coated glass, concrete: A = 10, B = 5, 6 dB). arXiv:1908.09762 eq. (15)."""
    try:
        a, b, s = {"low": (5.0, 0.03, 4.0), "high": (10.0, 5.0, 6.0)}[building]
    except KeyError:
        raise ValueError("building must be 'low' or 'high'") from None
    loss = 10 * np.log10(a + b * (np.asarray(fc, dtype=float) / 1e9) ** 2)
    return loss + (s * np.random.default_rng(rng).standard_normal(np.shape(loss)) if shadow else 0.0)


def los_probability_squared(d2d, scenario: str = "UMi", h_ut: float = 1.5):
    """LOS probability fitted to 28 and 73 GHz street measurements: the square of the
    usual law, with (22 m, 100 m) in UMi and (20 m, 160 m) in UMa (arXiv:2305.01828
    eqs. (1)-(2)). It falls faster than TR 38.901 beyond a few hundred metres."""
    try:
        d1, d2 = {"UMi": (22.0, 100.0), "UMa": (20.0, 160.0)}[scenario]
    except KeyError:
        raise ValueError("the squared law exists for UMi and UMa") from None
    d = np.maximum(np.asarray(d2d, dtype=float), 1e-3)
    p = np.minimum(d1 / d, 1) * (1 - np.exp(-d / d2)) + np.exp(-d / d2)
    if scenario == "UMa" and h_ut > 13:      # height term C of TR 38.901 Table 7.4.2-1
        c = ((np.minimum(h_ut, 23.0) - 13) / 10) ** 1.5
        p = p * (1 + c * 1.25 * (d / 100) ** 3 * np.exp(-d / 150) * (d > 18))
    return np.minimum(p, 1.0) ** 2


def delay_scale(scenario: str, fc: float, los: bool) -> float:
    """Propagon frequency adaptation: ratio of the measured mean
    omnidirectional RMS delay spread at ``fc`` (log-frequency interpolation of
    the measured 6.75-142 GHz values, held outside) to the one at the band of
    the temporal parameter set. Multiplying all delays by it keeps cluster
    and subpath powers and scales the delay spread to the measured trend."""
    t = tables()["measured_omni_ds_ns"].get(scenario)
    if t is None:                            # UMa, RMa, InF: the published sets as they are
        return 1.0
    st = "LOS" if los else "NLOS"
    band = parameter_set(scenario, fc, los)["f_ghz"]
    ds = lambda f: np.exp(_interp_logf(f, t["f_ghz"], np.log(t[st])))  # noqa: E731
    return float(ds(fc / 1e9) / ds(band))


_LOBE_KEYS = ("s_az_aoa", "s_el_aoa", "s_az_aod", "s_el_aod")


def parameter_set(scenario: str, fc: float, los: bool) -> dict:
    """Temporal and spatial parameters of the nearest measured band.

    InH below 28 GHz: the subpath angular-offset deviations (lobe RMS angular
    spreads) come from the 6.75 / 16.95 GHz measurements (arXiv:2409.03013
    Table I), interpolated in log-frequency up to the 28 GHz set and held
    below 6.75 GHz."""
    t = tables()["tcsl"][scenario]
    bands = sorted(float(k) for k in t if not k.startswith("_"))
    f = fc / 1e9
    b = min(bands, key=lambda x: abs(np.log10(x) - np.log10(f)))
    st = "LOS" if los else "NLOS"
    p = dict(t[f"{b:g}"][st])
    fr3 = tables().get("fr3_lobe_spread", {}).get(scenario)
    if fr3 and f < 28.0:
        fs = sorted(float(k) for k in fr3 if not k.startswith("_"))
        ref = t["28"][st]
        for k in _LOBE_KEYS:
            vals = [fr3[f"{x:g}"][st][k] for x in fs] + [ref[k]]
            p[k] = float(np.exp(_interp_logf(f, fs + [28.0], np.log(vals))))
        p["lobe_spread_source"] = "arXiv:2409.03013 Table I"
    return p


_FACTORS = None


def _ds_factors() -> dict:
    global _FACTORS
    if _FACTORS is None:
        with resources.files("propagon.data").joinpath("tcsl_ds_factor.json").open() as f:
            _FACTORS = json.load(f)
    return _FACTORS


def ds_calibration_factor(scenario: str, fc: float, los: bool) -> float:
    """Propagon calibration: delay multiplier that makes the median
    omnidirectional RMS delay spread of the parameter set equal to the median
    the parameter paper reports for its own simulator (see
    ``tools/fit_tcsl_ds.py``; 1.0 where no factor is stored)."""
    b = parameter_set(scenario, fc, los)["f_ghz"]
    t = _ds_factors().get(scenario, {})
    return float(t.get(f"{b:g}", {}).get("LOS" if los else "NLOS", 1.0))


@dataclass
class TCSLParams:
    """One parameter set (see ``data/tcsl_params.json`` for the names). Build
    from :func:`parameter_set` and change fields to use your own fits."""

    p: dict

    def __getattr__(self, k):
        try:
            return self.__dict__["p"][k]
        except KeyError as e:
            raise AttributeError(k) from e


@dataclass
class TCSLChannel:
    """One TCSL realisation (subpath level; delays in seconds, angles in
    degrees; elevation is measured from the horizon)."""

    fc: float
    distance: float
    los: bool
    pl_db: float
    delay: np.ndarray           # absolute delays t0 + tau_n + rho_mn
    power: np.ndarray           # linear, sums to 10^(-PL/10)
    phase: np.ndarray
    cluster: np.ndarray         # time-cluster index per subpath
    lobe_aod: np.ndarray
    lobe_aoa: np.ndarray
    aod: np.ndarray             # azimuth of departure, relative to the TX->RX bearing
    eod: np.ndarray             # elevation of departure
    aoa: np.ndarray             # azimuth of arrival, relative to the RX->TX bearing
    eoa: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def n_clusters(self):
        return int(self.cluster.max()) + 1 if self.cluster.size else 0

    @property
    def n_lobes(self):
        return int(self.lobe_aod.max()) + 1, int(self.lobe_aoa.max()) + 1

    def omni_pdp(self):
        """``(excess delay [s], power [linear])`` sorted by delay."""
        o = np.argsort(self.delay)
        return self.delay[o] - self.delay.min(), self.power[o]

    def delay_spread(self, power=None):
        p = self.power if power is None else power
        if p.sum() <= 0:
            return 0.0
        m = np.sum(p * self.delay) / p.sum()
        return float(np.sqrt(max(np.sum(p * self.delay ** 2) / p.sum() - m ** 2, 0)))

    def angular_spread(self, which="aoa"):
        """3GPP circular RMS spread (TR 38.901 Annex A) in degrees."""
        a = np.deg2rad(getattr(self, which))
        p = self.power / self.power.sum()
        return float(np.rad2deg(np.sqrt(-2 * np.log(min(abs(np.sum(p * np.exp(1j * a))), 1.0)))))

    def directional(self, tx_hpbw=(10.0, 10.0), rx_hpbw=(10.0, 10.0), tx_point=(0.0, 0.0),
                    rx_point=(0.0, 0.0), efficiency=0.7):
        """Subpath powers seen by horn antennas (Gaussian main lobe, eq. (38)-
        (39) of arXiv:1510.03081) pointed at ``(azimuth, elevation)`` with
        half-power beamwidths ``(azimuth, elevation)`` in degrees. Returns the
        weighted power per subpath (linear), including the antenna gains."""
        return (self.power * horn_gain(self.aod - tx_point[0], self.eod - tx_point[1], *tx_hpbw, efficiency)
                * horn_gain(self.aoa - rx_point[0], self.eoa - rx_point[1], *rx_hpbw, efficiency))

    def directional_delay_spread(self, rx_hpbw=(10.0, 10.0), threshold_db=None):
        """Directional RMS delay spreads with the RX horn pointed at each
        subpath (omnidirectional TX), as in the papers' validation."""
        out = []
        for i in range(self.delay.size):
            p = self.directional((360.0, 360.0), rx_hpbw, rx_point=(self.aoa[i], self.eoa[i]))
            if threshold_db is not None:
                p = np.where(p >= p.max() * 10 ** (-threshold_db / 10), p, 0)
            out.append(self.delay_spread(p))
        return np.array(out)

    def pas(self, which="aoa", step=1.0):
        """Azimuth power spectrum (omnidirectional, ``step``-degree bins)."""
        b = np.arange(-180, 180, step)
        a = (getattr(self, which) + 180) % 360 - 180
        h, _ = np.histogram(a, bins=np.append(b, 180), weights=self.power)
        return b, h


def horn_gain(daz, del_, hpbw_az, hpbw_el, efficiency=0.7):
    """Linear gain of a horn with a Gaussian main lobe and a floor 20 dB
    below the boresight gain (eq. (38)-(39), arXiv:1510.03081)."""
    if hpbw_az >= 360 and hpbw_el >= 180:
        return np.ones_like(np.asarray(daz, float))
    daz = (np.asarray(daz, float) + 180) % 360 - 180
    al, be = 4 * np.log(2) / hpbw_az ** 2, 4 * np.log(2) / hpbw_el ** 2
    g0 = 41253 * efficiency / (hpbw_az * hpbw_el)
    return np.maximum(g0 * np.exp(-al * daz ** 2 - be * np.asarray(del_, float) ** 2), g0 / 100)


class TCSLModel:
    """Measurement-based TCSL channel generator.

    ``scenario``: ``"UMi"`` (outdoor street, 28/73 GHz temporal-spatial sets),
    ``"InH"`` (indoor office, 28/140 GHz sets), ``"UMa"`` and ``"RMa"`` (macro cells,
    28/140 GHz sets) or ``"InF"`` (factory, 142 GHz set). ``bandwidth``: RF bandwidth
    in Hz; sets the outdoor intra-cluster delay resolution (the papers use
    400 MHz; Propagon accepts up to 1 GHz). ``atmosphere``: add P.676 gaseous
    absorption. ``params``: dict overriding fields of the parameter set.
    ``apply_threshold``: drop subpaths below the measurement dynamic range
    (path loss above ``max_pl_db``), as the papers do for validation.
    ``delay_scaling``: ``"measured"`` (default) scales all delays with
    :func:`delay_scale` so that the delay spread follows the measured
    6.75-142 GHz trend between and away from the parameter bands; ``"none"``
    reproduces the published parameter sets exactly. ``ds_calibration``
    (default ``True``) also multiplies all delays by
    :func:`ds_calibration_factor`, so the median omnidirectional delay spread
    of each set equals the median that its paper reports; ``False`` keeps the
    published procedure unscaled. ``h_bs``: base station height (m), for the
    rural path loss. ``los_model``: ``"3gpp"`` or ``"squared"``
    (:func:`los_probability_squared`, UMi and UMa). ``building``: ``"low"`` or
    ``"high"`` adds the loss into a building (:func:`o2i_loss_db`)."""

    def __init__(self, scenario: str = "UMi", bandwidth: float = 400e6, atmosphere: bool = False,
                 params: dict | None = None, apply_threshold: bool = True, align_los: bool = True,
                 delay_scaling: str = "measured", ds_calibration: bool = True, seed=None,
                 h_bs: float | None = None, los_model: str = "3gpp", building: str | None = None):
        if scenario not in ("UMi", "InH", "UMa", "RMa", "InF"):
            raise ValueError("scenario must be 'UMi', 'UMa', 'RMa', 'InH' or 'InF'")
        if los_model not in ("3gpp", "squared"):
            raise ValueError("los_model must be '3gpp' or 'squared'")
        if los_model == "squared":
            los_probability_squared(10.0, scenario)
        if building is not None:
            o2i_loss_db(1e9, building)
        self.h_bs = float({"UMi": 10.0, "UMa": 25.0, "RMa": 35.0, "InH": 3.0, "InF": 8.0}[scenario]
                          if h_bs is None else h_bs)
        self.los_model, self.building = los_model, building
        if not 0 < bandwidth <= 1e9:
            raise ValueError("bandwidth must be in (0, 1 GHz]")
        self.scenario, self.bandwidth, self.atmosphere = scenario, bandwidth, atmosphere
        self.overrides = dict(params or {})
        self.apply_threshold, self.align_los = apply_threshold, align_los
        if delay_scaling not in ("measured", "none"):
            raise ValueError("delay_scaling must be 'measured' or 'none'")
        self.delay_scaling = delay_scaling
        self.ds_calibration = bool(ds_calibration)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        from .random_fields import FieldBank
        self.fields = FieldBank(int(self.rng.integers(2 ** 31)) if seed is None else seed)

    # ------------------------------------------------------------------ #
    def los_probability(self, d2d, h_ut=1.5):
        if self.los_model == "squared":
            return los_probability_squared(d2d, self.scenario, h_ut)
        from .scenarios import get_scenario
        if self.scenario == "InF":           # the measurements do not name a sub-scenario
            return np.mean([get_scenario("InF-" + k).los_probability(d2d, h_ut) for k in ("SL", "DL", "SH", "DH")], 0)
        return get_scenario(self.scenario).los_probability(d2d, h_ut)

    def params(self, fc, los):
        p = parameter_set(self.scenario, fc, los)
        p.update(self.overrides)
        return p

    def generate(self, d: float, fc: float, los: bool | None = None, h_ut: float = 1.5,
                 rng=None, path_loss_db: float | None = None) -> TCSLChannel:
        """One channel for a TX-RX separation ``d`` (metres) at ``fc`` (Hz).
        ``path_loss_db`` replaces the drawn path loss.
        ``los=None`` draws the state from the TR 38.901 LOS probability of the
        scenario."""
        rng = self.rng if rng is None else np.random.default_rng(rng)
        if los is None:
            los = bool(rng.random() < float(self.los_probability(d, h_ut)))
        p = self.params(fc, los)
        if path_loss_db is None:
            pl, _, _ = ci_path_loss(d, fc, self.scenario, los, shadow=True, rng=rng, h_bs=self.h_bs)
            pl = float(pl) + (float(o2i_loss_db(fc, self.building, True, rng)) if self.building else 0.0)
            if self.atmosphere:
                from .absorption import gaseous_loss_db
                pl += float(gaseous_loss_db(fc / 1e9, d))
        else:
            pl = float(path_loss_db)
        if p["form"] == "outdoor":
            tau, rho, cl = self._temporal_outdoor(p, rng)
        else:
            tau, rho, cl = self._temporal_indoor(p, rng)
        # cluster and subpath powers (Step 7-8 / Step 5-6)
        Ncl = tau.size
        Pn = np.exp(-tau / p["Gamma"]) * 10 ** (p["sigma_Z"] * rng.standard_normal(Ncl) / 10)
        Pn = Pn / Pn.sum()
        pw = np.empty(rho.size)
        for n in range(Ncl):
            s = cl == n
            q = np.exp(-rho[s] / p["gamma"]) * 10 ** (p["sigma_U"] * rng.standard_normal(s.sum()) / 10)
            pw[s] = q / q.sum() * Pn[n]
        total = 10 ** (-pl / 10)
        pw = pw * total
        sc = delay_scale(self.scenario, fc, los) if self.delay_scaling == "measured" else 1.0
        cf = ds_calibration_factor(self.scenario, fc, los) if self.ds_calibration else 1.0
        p["ds_calibration"] = cf
        sc = sc * cf
        p["delay_scale"] = sc
        delay_ns = (tau[cl] + rho) * sc
        # spatial lobes (Step 11-12 / Step 8-10)
        if p.get("lobes") == "poisson+1":
            Ld, La = 1 + int(rng.poisson(p["mu_aod_lobes"])), 1 + int(rng.poisson(p["mu_aoa_lobes"]))
        elif p["form"] == "outdoor":
            Ld = int(min(p["L_max"], max(1, rng.poisson(p["mu_aod_lobes"]))))
            La = int(min(p["L_max"], max(1, rng.poisson(p["mu_aoa_lobes"]))))
        else:
            Ld = int(rng.integers(1, p["L_aod_max"] + 1))
            La = int(rng.integers(1, p["L_aoa_max"] + 1))
        az_d = rng.uniform(360 * np.arange(Ld) / Ld, 360 * (np.arange(Ld) + 1) / Ld)
        az_a = rng.uniform(360 * np.arange(La) / La, 360 * (np.arange(La) + 1) / La)
        el_d = rng.normal(p["mu_el_aod"], p["sigma_el_aod"], Ld)
        el_a = rng.normal(p["mu_el_aoa"], p["sigma_el_aoa"], La)
        if self.align_los and los:      # Propagon: first lobe on the LOS bearing
            az_d -= az_d[0]
            az_a -= az_a[0]
            el_d[0] = el_a[0] = 0.0
        S = pw.size
        i = rng.integers(0, Ld, S)
        j = rng.integers(0, La, S)
        aod = az_d[i] + rng.normal(0, p["s_az_aod"], S)
        eod = el_d[i] + rng.normal(0, p["s_el_aod"], S)
        if p["form"] == "outdoor" and "lobes" not in p:      # Laplace AOA azimuth offsets, eq. (37)
            aoa = az_a[j] + rng.laplace(0, p["s_az_aoa"] / np.sqrt(2), S)
        else:
            aoa = az_a[j] + rng.normal(0, p["s_az_aoa"], S)
        eoa = el_a[j] + rng.normal(0, p["s_el_aoa"], S)
        if self.align_los and los:      # the first subpath is the direct path
            k = int(np.argmin(delay_ns))
            i[k] = j[k] = 0
            aod[k], aoa[k] = 0.0, 0.0
            eod[k] = eoa[k] = 0.0
        phase = rng.uniform(0, 2 * np.pi, S)
        keep = np.ones(S, bool)
        if self.apply_threshold:
            with np.errstate(divide="ignore"):
                keep = -10 * np.log10(pw) <= p["max_pl_db"]
            if not keep.any():
                keep[np.argmax(pw)] = True
        t0 = d / C
        delay = t0 + delay_ns * 1e-9
        f = (lambda a: a[keep])
        eod, eoa = np.clip(eod, -90, 90), np.clip(eoa, -90, 90)
        return TCSLChannel(fc=fc, distance=float(d), los=bool(los), pl_db=pl, delay=f(delay), power=f(pw),
                           phase=f(phase), cluster=f(cl), lobe_aod=f(i), lobe_aoa=f(j),
                           aod=f((aod + 180) % 360 - 180), eod=f(eod),
                           aoa=f((aoa + 180) % 360 - 180), eoa=f(eoa), params=p)

    def channel(self, tx, rx, fc: float, segment_length: float = 12.5, transition: float = 0.3,
                los=None, xpr_db: float | None = None, rng=None):
        """Channel of a moving user, as a :class:`~propagon.Channel` over the track of ``rx``
        (a :class:`~propagon.Receiver`) from the fixed ``tx`` (a :class:`~propagon.Transmitter`).

        Shadow fading and the LOS state come from maps shared by all users of the base
        station. Each ``segment_length`` (10 to 15 m) of the track draws its own clusters,
        whose paths follow the exact geometry of their reflections; over the
        ``transition`` share around each boundary the clusters are exchanged one at a
        time. ``los`` forces the state. The small-scale paths of two users are
        independent, also when the users stand close together. See :mod:`propagon.tcsl_track`."""
        from .tcsl_track import track_channel
        return track_channel(self, tx, rx, fc, segment_length, transition, los, xpr_db, rng)

    # ------------------------------------------------------------------ #
    def _temporal_outdoor(self, p, rng):
        """arXiv:1510.03081 Steps 3-6; sets above 100 GHz arXiv:2305.01828 Table 3 (delays in ns)."""
        N = int(rng.integers(1, p["N_max"] + 1))
        if "M_max" in p:
            M = rng.integers(1, p["M_max"] + 1, N)
        else:
            M = np.floor(rng.exponential(p["mu_s"], N)).astype(int) + 1
        bb_ns = 1e9 / self.bandwidth                     # delay resolution 1/B (ns)
        rho, cl = [], []
        for n in range(N):
            if "X_max" in p:
                rho.append((bb_ns * np.arange(M[n])) ** (1 + rng.uniform(0, p["X_max"])))
            else:
                rho.append(np.r_[0.0, np.sort(rng.exponential(p["mu_rho"], M[n] - 1))])
            cl.append(np.full(M[n], n))
        tpp = rng.exponential(p["mu_tau"], N)
        dt = np.sort(tpp) - tpp.min()
        tau = np.zeros(N)
        for n in range(1, N):
            tau[n] = tau[n - 1] + rho[n - 1][-1] + dt[n] + p["mti_ns"]
        return tau, np.concatenate(rho), np.concatenate(cl)

    def _temporal_indoor(self, p, rng):
        """arXiv:2103.17127 Table IV Steps 1-4 (delays in ns)."""
        N = int(rng.poisson(p["lambda_c"])) + 1
        M = np.where(rng.random(N) < p["beta_s"], np.floor(rng.exponential(p["mu_s"], N)), 0).astype(int) + 1
        if p["tau_dist"] == "logn":
            # logn(mu, sigma) of the table: parameters of ln(tau) (ns)
            tpp = rng.lognormal(p["tau_mean"], p["tau_std"], N)
        elif p["tau_dist"] == "gamma":       # InF, arXiv:2305.01828 Table 3
            tpp = rng.gamma(p["tau_shape"], p["tau_scale"], N)
        else:
            tpp = rng.exponential(p["tau_mean"], N)
        dt = np.sort(tpp) - tpp.min()
        rho, cl = [], []
        for n in range(N):
            r = (rng.gamma(p["rho_shape"], p["rho_scale"], M[n] - 1) if "rho_shape" in p
                 else rng.exponential(p["mu_rho"], M[n] - 1))
            rho.append(np.concatenate([[0.0], np.sort(r)]))
            cl.append(np.full(M[n], n))
        tau = np.zeros(N)
        for n in range(1, N):
            tau[n] = tau[n - 1] + rho[n - 1][-1] + dt[n] + p["mti_ns"]
        return tau, np.concatenate(rho), np.concatenate(cl)

    # ------------------------------------------------------------------ #
    def paths(self, tx, rx, fc: float, los=None, xpr_db: float | None = None, rng=None, h_ut=None):
        """Channels from ``tx`` (3,) to each ``rx`` (N, 3) as a
        :class:`~propagon.raytrace.Paths` object (kind 6 = statistical), ready
        for :meth:`~propagon.raytrace.Paths.to_channel`, blockage and
        coverage tools. ``xpr_db``: cross-polarization ratio of each subpath
        (``None``: co-polarized only). ``los``: bool, array per RX or ``None``
        (drawn)."""
        from .hybrid import _ray_matrix
        from .raytrace import Paths
        rng = self.rng if rng is None else np.random.default_rng(rng)
        tx = np.asarray(tx, float)
        rx = np.atleast_2d(np.asarray(rx, float))
        N = rx.shape[0]
        los_arr = [None] * N if los is None else np.broadcast_to(np.asarray(los, object), (N,))
        chans = []
        for k in range(N):
            v = rx[k] - tx
            d = float(np.linalg.norm(v))
            hu = rx[k, 2] if h_ut is None else h_ut
            chans.append(self.generate(max(d, 1.0), fc, los=los_arr[k], h_ut=hu, rng=rng))
        P = max(c.delay.size for c in chans)
        a = np.zeros((N, P, 2, 2), complex)
        delay = np.zeros((N, P))
        dod = np.zeros((N, P, 3))
        doa = np.zeros((N, P, 3))
        kind = np.full((N, P), KIND_STATISTICAL)
        valid = np.zeros((N, P), bool)
        for k, c in enumerate(chans):
            v = rx[k] - tx
            bear = np.rad2deg(np.arctan2(v[1], v[0]))
            S = c.delay.size
            kappa = np.inf if xpr_db is None else 10 ** (xpr_db / 10)
            ph = np.concatenate([c.phase[:, None], rng.uniform(0, 2 * np.pi, (S, 3))], 1)
            if np.isinf(kappa):
                m = np.zeros((S, 2, 2), complex)
                m[:, 0, 0] = np.sqrt(c.power) * np.exp(1j * ph[:, 0])
                m[:, 1, 1] = np.sqrt(c.power) * np.exp(1j * ph[:, 3])
            else:
                m = _ray_matrix(c.power, kappa, ph)
            o = np.argsort(c.delay)
            a[k, :S] = m[o]
            delay[k, :S] = c.delay[o]
            dod[k, :S] = _dir(bear + c.aod[o], c.eod[o])
            doa[k, :S] = _dir(bear + 180 + c.aoa[o], c.eoa[o])
            valid[k, :S] = True
            if c.los and self.align_los:   # exact geometric direct path
                kind[k, 0] = 0
                u = v / max(np.linalg.norm(v), 1e-9)
                dod[k, 0], doa[k, 0] = u, -u
        nan = np.full((N, P, 1, 3), np.nan)
        info = dict(model="tcsl", scenario=self.scenario, channels=chans)
        return Paths(tx=tx.copy(), rx=rx.copy(), fc=fc, a=a, delay=delay, dod=dod, doa=doa, kind=kind,
                     order=np.zeros((N, P), int), points=nan, faces=np.full((N, P, 1), -1), valid=valid,
                     info=info)


def _dir(az_deg, el_deg):
    a, e = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
