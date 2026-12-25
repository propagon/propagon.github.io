"""Link-level channel models of 3GPP TR 38.901 Clause 7.7: CDL-A..E and TDL-A..E.

* :class:`CDL` - clustered delay line models (Tables 7.7.1-1..5) with
  delay scaling (Sec. 7.7.3), K-factor change (Sec. 7.7.6), angle
  translation and scaling (Sec. 7.7.5.1, Annex A.3-A.5, including the
  LOS-preserving variant of eq. 7.7-6), brick-wall delay windows and MIMO
  channel coefficients for any :class:`~propagon.AntennaArray` or
  :class:`~propagon.PatternArray` (Steps 1-4 of Sec. 7.7.1, i.e. Steps 10-11
  of Sec. 7.5 with every cluster a "weaker" cluster).
* :meth:`CDL.spatial_filter` - TDL models derived from a CDL with spatial
  filters at TX and RX (Sec. 7.7.4, eq. 7.7-4).
* :class:`TDL` - tapped delay line models (Tables 7.7.2-1..5) with Jakes
  Doppler fading, a specular component at 0.7 f_D for the Ricean first tap of
  TDL-D/E, and optional Kronecker antenna correlation (Sec. 7.7.5.2), e.g.
  the TS 36.104 Annex B.5 matrices (:func:`correlation_36104`).
* The LTE EPA / EVA / ETU profiles of TS 36.104 Annex B.2 (``TDL.from_3gpp("EVA")``)
  and the V2X CDLs of TR 37.885 Sec. 6.2.3.1 (``CDL.from_3gpp("V2X-Urban-LOS")``).
* Dual mobility and moving scatterers (TR 38.901 Sec. 7.6.10) in
  :meth:`CDL.channel`.

All tables are read from ``data/tr38901_cdl.json``, extracted from the 3GPP
Word file by ``tools/extract_38901_cdl_tables.py``.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

from .antenna import AntennaArray
from .clusters import RAY_OFFSETS
from .geometry import SPEED_OF_LIGHT, angles_of, unit_vector

MODELS = ("A", "B", "C", "D", "E")
_TABLES = None

#: Example delay spreads of Table 7.7.3-1, seconds.
DELAY_SPREADS = {"very short": 10e-9, "short": 30e-9, "nominal": 100e-9,
                 "long": 300e-9, "very long": 1000e-9}


def tables() -> dict:
    """The Clause 7.7 tables as stored in ``data/tr38901_cdl.json``."""
    global _TABLES
    if _TABLES is None:
        with resources.files("propagon.data").joinpath("tr38901_cdl.json").open() as fh:
            _TABLES = json.load(fh)
    return _TABLES


#: TR 37.885 V2X CDL names.
V2X_MODELS = ("Urban-LOS", "Urban-NLOS", "Urban-NLOSv", "Highway-LOS", "Highway-NLOSv")
#: TS 36.104 Annex B.2 profiles.
LTE_MODELS = ("EPA", "EVA", "ETU")


def _model(name: str, extra=()) -> str:
    m = name.upper().replace("CDL", "").replace("TDL", "").strip("-_ ")
    if m in MODELS:
        return m
    for e in extra:
        if name.upper().replace("V2X", "").replace("_", "-").strip("- ") == e.upper():
            return e
    raise ValueError(f"unknown model {name!r}; use one of {', '.join(MODELS + tuple(extra))}")


def scenario_delay_spread(scenario: str, profile: str = "normal", fc: float = 3.5e9) -> float:
    """Scenario-specific delay spread of Table 7.7.3-2 (for information), seconds.

    ``scenario`` is one of the table's rows (``"Indoor office"``,
    ``"UMi Street-canyon"``, ``"UMa"``, ``"RMa & RMa O2I"``,
    ``"UMi / UMa O2I"``; short names such as ``"InH"``, ``"UMi"``, ``"RMa"``
    or ``"O2I"`` work too), ``profile`` is ``"short"``, ``"normal"`` or
    ``"long"``. The value at the nearest tabulated frequency is returned.
    """
    t = tables()["delay_spread_scenarios_ns"]
    alias = {"inh": "Indoor office", "indoor": "Indoor office", "umi": "UMi Street-canyon",
             "uma": "UMa", "rma": "RMa & RMa O2I", "o2i": "UMi / UMa O2I"}
    key = alias.get(scenario.lower(), scenario)
    rows = t["values"][key]
    vals = rows[profile.lower()]
    f = np.asarray(t["fc_ghz"])
    v = vals[int(np.argmin(np.abs(f - fc / 1e9)))]
    if v is None:
        raise ValueError(f"Table 7.7.3-2 has no {profile} value for {key} at {fc / 1e9:g} GHz")
    return v * 1e-9


# --------------------------------------------------------------------------- #
# Annex A.3 - A.5
def wrap180(a):
    """Wrap angles in degrees to the half-open interval (-180, 180]."""
    return -((-np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0)


def angular_spread(angles_deg, powers) -> float:
    """Cluster angular spread of TR 38.901 Annex A.3 (eq. A-3), degrees."""
    p = np.asarray(powers, dtype=float)
    z = np.sum(np.exp(1j * np.deg2rad(angles_deg)) * p) / p.sum()
    return float(np.rad2deg(np.sqrt(max(-2.0 * np.log(max(abs(z), 1e-300)), 0.0))))


def mean_angle(angles_deg, powers) -> float:
    """Power-weighted cluster mean angle of Annex A.4 (eq. A-4), degrees."""
    return float(np.rad2deg(np.angle(np.sum(np.exp(1j * np.deg2rad(angles_deg)) * powers))))


def scale_factor(angles_deg, powers, desired_deg: float, x_max: float = 60.0):
    """Smallest s >= 0 with AS(s * WrapTo180(phi)) = AS_desired (Annex A.5, eq. A-5).

    The angles are taken relative to their power-weighted mean (eq. 7.7-5b),
    which reproduces Table 7.7.5.1-1. Returns ``None`` when no such s exists
    below ``x_max`` (the table's "N/A").
    """
    phi = wrap180(np.asarray(angles_deg, float) - mean_angle(angles_deg, powers))
    p = np.asarray(powers, float)
    xs = np.linspace(0.0, x_max, int(x_max * 400) + 1)
    z = np.exp(1j * np.deg2rad(xs[:, None] * phi[None])) @ p / p.sum()
    a = np.rad2deg(np.sqrt(np.maximum(-2 * np.log(np.maximum(np.abs(z), 1e-300)), 0)))
    above = np.nonzero(a >= desired_deg)[0]
    if above.size == 0:
        return None
    i = above[0]
    if i == 0:
        return 0.0
    lo, hi = xs[i - 1], xs[i]          # bisection on the first crossing
    f = lambda x: angular_spread(x * phi, p) - desired_deg
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _rms_delay(delays, powers_lin) -> float:
    pw = np.asarray(powers_lin, float) / np.sum(powers_lin)
    m = np.sum(pw * delays)
    return float(np.sqrt(max(np.sum(pw * np.asarray(delays) ** 2) - m ** 2, 0.0)))


def _k_model_db(p_db, los) -> float:
    """eq. (7.7.6-2)."""
    return float(p_db[los][0] - 10 * np.log10(np.sum(10 ** (p_db[~los] / 10))))


# --------------------------------------------------------------------------- #
class _Profile:
    """Shared delay / power handling of CDL and TDL models."""

    delays: np.ndarray
    powers_db: np.ndarray
    los: np.ndarray
    delay_spread: float

    @property
    def powers(self) -> np.ndarray:
        """Linear path powers normalised to sum 1."""
        p = 10 ** (self.powers_db / 10)
        return p / p.sum()

    @property
    def delays_s(self) -> np.ndarray:
        """Path delays in seconds (normalised delays times ``delay_spread``)."""
        return self.delays * self.delay_spread

    @property
    def is_los(self) -> bool:
        return bool(self.los.any())

    def rms_delay_spread(self) -> float:
        """RMS delay spread of the profile in seconds."""
        return _rms_delay(self.delays_s, self.powers)

    def k_factor_db(self) -> float | None:
        """Model K-factor of eq. (7.7.6-2), or ``None`` for NLOS models."""
        return _k_model_db(self.powers_db, self.los) if self.is_los else None

    def scale_delays(self, delay_spread: float):
        """Copy with the delays scaled to ``delay_spread`` seconds (eq. 7.7-1).

        Strings from Table 7.7.3-1 (``"nominal"``, ``"long"``, ...) work too.
        """
        new = self.copy()
        new.delay_spread = float(DELAY_SPREADS[delay_spread.lower()]
                                 if isinstance(delay_spread, str) else delay_spread)
        return new

    def set_k_factor(self, k_db: float):
        """Copy with K-factor ``k_db`` (Sec. 7.7.6, eqs. 7.7.6-1/2).

        The Laplacian clusters / Rayleigh taps are scaled by K_model - K_desired
        and the normalised delays are divided by the new rms delay spread so
        the profile again has DS = 1.
        """
        if not self.is_los:
            raise ValueError("only the LOS models D and E have a K-factor")
        new = self.copy()
        p = new.powers_db.copy()
        p[~new.los] = p[~new.los] - k_db + _k_model_db(p, new.los)
        new.powers_db = p
        new.delays = new.delays / _rms_delay(new.delays, 10 ** (p / 10))
        return new

    def window(self, max_delay: float, min_delay: float = 0.0):
        """Brick-wall delay window (Sec. 7.7.1): keep paths with
        ``min_delay <= delay <= max_delay`` (seconds) and re-normalise the power."""
        keep = (self.delays_s >= min_delay - 1e-15) & (self.delays_s <= max_delay + 1e-15)
        if not keep.any():
            raise ValueError("the window removes every path")
        new = self.copy()
        new._select(keep)
        # power normalisation happens implicitly: .powers always sums to 1
        return new

    def copy(self):
        return copy.deepcopy(self)


@dataclass
class CDL(_Profile):
    """A clustered delay line model of TR 38.901 Sec. 7.7.1.

    Angles are in degrees; ``delays`` are normalised (DS = 1 for the tabulated
    models) and :attr:`delays_s` multiplies them by ``delay_spread``. ``los``
    marks the specular LOS row of CDL-D/E. Build the 3GPP models with
    :meth:`from_3gpp`; any other set of clusters works too.
    """

    delays: np.ndarray
    powers_db: np.ndarray
    aod: np.ndarray
    aoa: np.ndarray
    zod: np.ndarray
    zoa: np.ndarray
    los: np.ndarray
    c_asd: float
    c_asa: float
    c_zsd: float
    c_zsa: float
    xpr_db: float
    delay_spread: float = 100e-9
    name: str = "CDL"

    def __post_init__(self):
        for k in ("delays", "powers_db", "aod", "aoa", "zod", "zoa"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=float))
        self.los = np.asarray(self.los, dtype=bool)

    @classmethod
    def from_3gpp(cls, model: str = "A", delay_spread=None, k_factor_db: float | None = None,
                  **angle_scaling) -> CDL:
        """CDL-A..E of Tables 7.7.1-1..5, or a TR 37.885 V2X CDL (:data:`V2X_MODELS`).

        The V2X models have absolute delays; they keep their own delay spread
        unless ``delay_spread`` is given. ``delay_spread`` in seconds (default 100 ns) or a Table 7.7.3-1 name, ``k_factor_db``
        for CDL-D/E, and any keyword of :meth:`scale_angles` (``asd``,
        ``mean_aod``, ``keep_los`` ...).
        """
        m = _model(model, V2X_MODELS)
        v2x = m in V2X_MODELS
        t = tables()["v2x"][m] if v2x else tables()["cdl"][m]
        rows = t["clusters"]
        d = np.array([r["delay_ns" if v2x else "delay"] for r in rows], float)
        cdl = cls(delays=d, powers_db=[r["power_db"] for r in rows],
                  aod=[r["aod"] for r in rows], aoa=[r["aoa"] for r in rows],
                  zod=[r["zod"] for r in rows], zoa=[r["zoa"] for r in rows],
                  los=[r["los"] for r in rows], c_asd=t["c_asd"], c_asa=t["c_asa"],
                  c_zsd=t["c_zsd"], c_zsa=t["c_zsa"], xpr_db=t["xpr_db"],
                  name=f"V2X-CDL-{m}" if v2x else f"CDL-{m}")
        if v2x:      # absolute delays: normalise to DS = 1 and keep the native spread
            ds = _rms_delay(d, 10 ** (cdl.powers_db / 10))
            cdl.delays = d / ds
            cdl.delay_spread = ds * 1e-9
            if delay_spread is None:
                delay_spread = cdl.delay_spread
        cdl = cdl.scale_delays(100e-9 if delay_spread is None else delay_spread)
        if k_factor_db is not None:
            cdl = cdl.set_k_factor(k_factor_db)
        if angle_scaling:
            cdl = cdl.scale_angles(**angle_scaling)
        return cdl

    @property
    def n_clusters(self) -> int:
        return self.delays.size

    def _select(self, keep):
        for k in ("delays", "powers_db", "aod", "aoa", "zod", "zoa", "los"):
            setattr(self, k, getattr(self, k)[keep])

    # ------------------------------------------------------------------ #
    def angle_spread(self, kind: str) -> float:
        """Cluster angular spread (Annex A.3) of ``"aod"``, ``"aoa"``, ``"zod"`` or ``"zoa"``."""
        return angular_spread(getattr(self, kind.lower()), self.powers)

    def mean(self, kind: str) -> float:
        """Power-weighted cluster mean angle (Annex A.4)."""
        return mean_angle(getattr(self, kind.lower()), self.powers)

    def scale_factor(self, kind: str, desired_deg: float):
        """Scale factor s of Annex A.5 for a desired spread (cf. Table 7.7.5.1-1)."""
        return scale_factor(getattr(self, kind.lower()), self.powers, desired_deg)

    def scale_angles(self, asd=None, asa=None, zsd=None, zsa=None, mean_aod=None,
                     mean_aoa=None, mean_zod=None, mean_zoa=None, keep_los: bool = False,
                     **factors) -> CDL:
        """Copy with translated and scaled cluster angles (Sec. 7.7.5.1).

        ``asd``/``asa``/``zsd``/``zsa`` are desired rms cluster spreads in
        degrees (the scale factor follows Annex A.5); ``s_aod=...`` etc. give
        the scale factor directly. ``mean_*`` are desired mean angles (default:
        the model's mean). With ``keep_los`` (CDL-D/E) the LOS angle stays put
        (eq. 7.7-6) instead of the mean. Azimuths are wrapped to (-180, 180],
        zeniths clipped to [0, 180].
        """
        new = self.copy()
        p = self.powers
        spec = {"aod": (asd, mean_aod), "aoa": (asa, mean_aoa),
                "zod": (zsd, mean_zod), "zoa": (zsa, mean_zoa)}
        for kind, (spread, mu_des) in spec.items():
            s = factors.pop(f"s_{kind}", None)
            if spread is None and s is None and mu_des is None:
                continue
            phi = getattr(self, kind)
            if s is None:
                s = 1.0 if spread is None else scale_factor(phi, p, spread)
                if s is None:
                    raise ValueError(f"{self.name}: a {kind.upper()} spread of {spread} deg "
                                     "cannot be reached by scaling (Table 7.7.5.1-1 'N/A')")
            mu_model = mean_angle(phi, p)
            inter = s * wrap180(phi - mu_model)                          # (7.7-5b, 5c)
            if keep_los and self.is_los:
                i = int(np.nonzero(self.los)[0][0])
                out = inter - inter[i] + phi[i]                          # (7.7-6b, 6a)
            else:
                mu_i = mean_angle(inter, p)
                out = inter - mu_i + (mu_model if mu_des is None else mu_des)  # (7.7-5a, 5d)
            if kind in ("aod", "aoa"):
                out = wrap180(out)
            else:
                out = np.clip(out, 0.0, 180.0)
            setattr(new, kind, out)
        if factors:
            raise TypeError(f"unknown arguments {sorted(factors)}")
        return new

    # ------------------------------------------------------------------ #
    def rays(self, rng=None) -> dict:
        """Ray angles with random coupling (Steps 1-3 of Sec. 7.7.1).

        Returns ``(N, M)`` arrays ``aod``, ``aoa``, ``zod``, ``zoa`` (degrees,
        M = 20 rays of Table 7.5-3; the LOS row has all rays on its cluster
        angle), ``weight`` (power share of each ray, rows sum to 1), ``xpr``
        (linear, eq. 7.7-0b) and the cluster ``powers``.
        """
        rng = np.random.default_rng(rng)
        N, M = self.n_clusters, RAY_OFFSETS.size
        a = RAY_OFFSETS[None, :]
        out = {}
        for kind, c in (("aod", self.c_asd), ("aoa", self.c_asa),
                        ("zod", self.c_zsd), ("zoa", self.c_zsa)):
            ang = getattr(self, kind)[:, None] + c * a                   # (7.7-0a)
            if kind != "aod":                                            # Step 2: coupling
                perm = np.argsort(rng.random((N, M)), axis=1)
                ang = np.take_along_axis(ang, perm, axis=1)
            ang = np.where(self.los[:, None], getattr(self, kind)[:, None], ang)
            out[kind] = wrap180(ang) if kind in ("aod", "aoa") else np.clip(ang, 0, 180)
        w = np.full((N, M), 1.0 / M)
        w[self.los] = 0.0
        w[self.los, 0] = 1.0
        out["weight"] = w
        out["xpr"] = np.full((N, M), 10 ** (self.xpr_db / 10))
        out["powers"] = self.powers
        return out

    def channel(self, fc: float, tx_array=None, rx_array=None, tx_orientation=(0.0, 0.0, 0.0),
                rx_orientation=(0.0, 0.0, 0.0), speed: float = 0.0, direction=(0.0, 90.0),
                times=None, rng=None, tx_speed: float = 0.0, tx_direction=(0.0, 90.0),
                scatterer_speed: float = 0.0, mobile_fraction: float = 0.2):
        """MIMO channel coefficients (Step 4 of Sec. 7.7.1 = Sec. 7.5 Steps 10-11).

        ``tx_array``/``rx_array`` are :class:`~propagon.AntennaArray` or
        :class:`~propagon.PatternArray` (default: one vertically polarised
        isotropic element), with ``(bearing, downtilt, slant)`` orientations
        in degrees. The receiver moves at ``speed`` m/s towards
        ``direction = (azimuth, zenith)`` degrees (eq. 7.5-25); ``times`` are
        the snapshot times in seconds. A moving transmitter (``tx_speed``,
        ``tx_direction``) and moving scatterers follow the dual-mobility
        Doppler of Sec. 7.6.10 (eqs. 7.6-45/46): each non-LOS ray gets
        ``2 alpha D`` with alpha ~ Bernoulli(``mobile_fraction``) and
        D ~ U(-``scatterer_speed``, ``scatterer_speed``) (as used by TR 37.885
        for sidelink). Random initial phases per ray and
        polarisation (Step 10) come from ``rng``; the LOS row uses the
        polarisation matrix diag(1, -1).

        Returns a :class:`~propagon.Channel` with one path per cluster,
        ``coeff`` shape ``(T, n_rx_ports, n_tx_ports, N)``, unit total power
        for isotropic antennas, no path loss, and relative ``delays``.
        """
        from .simulation import Channel

        rng = np.random.default_rng(rng)
        tx_array = (tx_array or AntennaArray.omni()).with_fc(fc)
        rx_array = (rx_array or AntennaArray.omni()).with_fc(fc)
        t = np.zeros(1) if times is None else np.atleast_1d(np.asarray(times, float))
        lam = SPEED_OF_LIGHT / fc
        r = self.rays(rng)
        N, M = r["aod"].shape
        d_tx = unit_vector(np.deg2rad(r["zod"]), np.deg2rad(r["aod"]))   # (N, M, 3)
        d_rx = unit_vector(np.deg2rad(r["zoa"]), np.deg2rad(r["aoa"]))
        Ft_t, Ft_p = tx_array.field_gcs(d_tx, tx_orientation)           # (N, M, S)
        Fr_t, Fr_p = rx_array.field_gcs(d_rx, rx_orientation)           # (N, M, U)
        k = 2 * np.pi / lam
        ph_tx = np.exp(1j * k * d_tx @ tx_array.positions_gcs(tx_orientation).T)  # (N, M, S)
        ph_rx = np.exp(1j * k * d_rx @ rx_array.positions_gcs(rx_orientation).T)
        phase = np.exp(1j * rng.uniform(-np.pi, np.pi, (N, M, 4)))
        ik = 1.0 / np.sqrt(r["xpr"])
        P = np.zeros((N, M, 4), dtype=complex)
        P[..., 0], P[..., 1] = phase[..., 0], ik * phase[..., 1]
        P[..., 2], P[..., 3] = ik * phase[..., 2], phase[..., 3]
        P[self.los] = np.array([1, 0, 0, -1], dtype=complex)
        # polarisation-coupled field product per ray: (N, M, U, S)
        G = (Fr_t[..., :, None] * (P[..., 0, None, None] * Ft_t[..., None, :]
                                   + P[..., 1, None, None] * Ft_p[..., None, :])
             + Fr_p[..., :, None] * (P[..., 2, None, None] * Ft_t[..., None, :]
                                     + P[..., 3, None, None] * Ft_p[..., None, :]))
        G = G * ph_rx[..., :, None] * ph_tx[..., None, :]
        amp = np.sqrt(r["powers"][:, None] * r["weight"])                # (N, M)
        az, ze = np.deg2rad(direction[0]), np.deg2rad(direction[1])
        v = speed * unit_vector(ze, az)
        v_tx = tx_speed * unit_vector(np.deg2rad(tx_direction[1]), np.deg2rad(tx_direction[0]))
        nu = (d_rx @ v + d_tx @ v_tx) / lam                              # (N, M) Doppler [Hz]
        if scatterer_speed > 0:                                          # (7.6-46)
            alpha = rng.random((N, M)) < mobile_fraction
            D = rng.uniform(-scatterer_speed, scatterer_speed, (N, M))
            nu = nu + np.where(self.los[:, None], 0.0, 2 * alpha * D / lam)
        dop = np.exp(1j * 2 * np.pi * nu[None] * t[:, None, None])       # (T, N, M)
        coeff = np.einsum("tnm,nm,nmus->tusn", dop, amp, G)
        W_tx, W_rx = tx_array.port_weights(), rx_array.port_weights()
        if W_tx is not None:
            coeff = np.einsum("tusp,sb->tubp", coeff, W_tx)
        if W_rx is not None:
            coeff = np.einsum("tusp,ua->tasp", coeff, W_rx)
        delays = np.repeat(self.delays_s[None], t.size, axis=0)
        info = dict(power=self.powers, aod=self.aod.copy(), aoa=self.aoa.copy(),
                    zod=self.zod.copy(), zoa=self.zoa.copy(), los=self.los.copy(),
                    doppler=np.sum(nu * r["weight"], axis=1))
        return Channel(coeff=coeff, delays=delays, fc=fc, times=t,
                       rx_positions=v[None] * t[:, None], tx_position=np.zeros(3),
                       state="LOS" if self.is_los else "NLOS", los=self.is_los,
                       loss_db=np.zeros(t.size),
                       lsp={"DS": self.rms_delay_spread(), "K": self.k_factor_db() or 0.0},
                       path_info=info, name=self.name)

    # ------------------------------------------------------------------ #
    def spatial_filter(self, tx_filter="isotropic", rx_filter="isotropic",
                       tx_pointing="dominant", rx_pointing="dominant") -> TDL:
        """TDL model from this CDL via spatial filters (Sec. 7.7.4, eq. 7.7-4).

        A filter is ``"isotropic"`` (eq. 7.7-2), ``("rect", beamwidth_deg)``
        (eq. 7.7-3), ``("sector", hpbw_deg, max_att_db)`` (the simplified
        parabolic pattern of ITU-R M.2135 in azimuth and elevation) or a
        callable ``A(theta_deg, phi_deg)`` returning linear power gain in the
        filter's local coordinates (boresight at theta = 90, phi = 0).
        Pointing is ``"dominant"`` (the strongest cluster, step 3a) or a
        ``(zenith, azimuth)`` pair in degrees (step 3b). The filter is rotated
        so the pointing direction sits at its boresight. Taps with the same
        delay are kept separate; powers are re-normalised to sum 1.
        """
        p = self.powers
        i_dom = int(np.argmax(p))

        def gain(filt, pointing, zen, az):
            A = _filter(filt)
            tp, pp = (zen[i_dom], az[i_dom]) if isinstance(pointing, str) else pointing
            d = unit_vector(np.deg2rad(zen), np.deg2rad(az))
            R = _rot_to_boresight(np.deg2rad(tp), np.deg2rad(pp))
            dl = d @ R                      # = R^T d for each row
            th, ph = angles_of(dl)
            return np.asarray(A(np.rad2deg(th), np.rad2deg(ph)), float)

        pn = p * gain(rx_filter, rx_pointing, self.zoa, self.aoa) * \
            gain(tx_filter, tx_pointing, self.zod, self.aod)
        if pn.sum() <= 0:
            raise ValueError("the spatial filters remove every cluster")
        keep = pn > 0
        return TDL(delays=self.delays[keep], powers_db=10 * np.log10(pn[keep] / pn.sum()),
                   los=self.los[keep], delay_spread=self.delay_spread,
                   name=f"{self.name} (filtered)")

    def to_tdl(self) -> TDL:
        """The TDL with isotropic antennas (the Sec. 7.7.2 TDLs come from this)."""
        return self.spatial_filter()


def _rot_to_boresight(theta_p, phi_p):
    """Rotation matrix whose columns are the filter's local x, y, z axes in GCS
    such that local boresight (theta=90, phi=0) points at (theta_p, phi_p)."""
    x = unit_vector(theta_p, phi_p)
    y = np.array([-np.sin(phi_p), np.cos(phi_p), 0.0])
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def _filter(f):
    if callable(f):
        return f
    if isinstance(f, str):
        f = (f,)
    kind = f[0].lower()
    if kind in ("isotropic", "omni"):
        return lambda th, ph: np.ones(np.broadcast(th, ph).shape)
    if kind in ("rect", "rectangular"):
        bw = float(f[1])
        return lambda th, ph: ((np.abs(th - 90) <= bw / 2) & (np.abs(ph) <= bw / 2)).astype(float)
    if kind == "sector":
        hpbw = float(f[1]) if len(f) > 1 else 65.0
        am = float(f[2]) if len(f) > 2 else 20.0

        def A(th, ph):
            ah = -np.minimum(12 * (np.asarray(ph) / hpbw) ** 2, am)
            av = -np.minimum(12 * ((np.asarray(th) - 90) / hpbw) ** 2, am)
            return 10 ** (-np.minimum(-(ah + av), am) / 10)
        return A
    raise ValueError(f"unknown spatial filter {f!r}")


# --------------------------------------------------------------------------- #
@dataclass
class TDL(_Profile):
    """A tapped delay line model of TR 38.901 Sec. 7.7.2.

    ``los`` marks the specular part of the Ricean first tap of TDL-D/E; the
    Rayleigh row at the same delay is its diffuse part (the two form one tap).
    """

    delays: np.ndarray
    powers_db: np.ndarray
    los: np.ndarray
    delay_spread: float = 100e-9
    name: str = "TDL"
    _extra: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.delays = np.asarray(self.delays, float)
        self.powers_db = np.asarray(self.powers_db, float)
        self.los = np.asarray(self.los, bool)

    @classmethod
    def from_3gpp(cls, model: str = "A", delay_spread=None,
                  k_factor_db: float | None = None) -> TDL:
        """TDL-A..E of Tables 7.7.2-1..5 (delay spread in s, default 100 ns, or a Table 7.7.3-1 name).

        ``"EPA"``, ``"EVA"`` and ``"ETU"`` give the TS 36.104 Annex B.2 profiles
        with their absolute delays unless ``delay_spread`` is given; use them with ``max_doppler`` 5, 70 or 300 Hz.
        """
        m = _model(model, LTE_MODELS)
        if m in LTE_MODELS:
            dd = np.array(tables()["lte"]["taps_ns_db"][m], float)
            ds = _rms_delay(dd[:, 0], 10 ** (dd[:, 1] / 10))
            tdl = cls(delays=dd[:, 0] / ds, powers_db=dd[:, 1], los=np.zeros(len(dd), bool),
                      delay_spread=ds * 1e-9, name=m)
            if delay_spread is not None:
                tdl = tdl.scale_delays(delay_spread)
            return tdl
        t = tables()["tdl"][m]
        rows = t["taps"]
        tdl = cls(delays=[r["delay"] for r in rows], powers_db=[r["power_db"] for r in rows],
                  los=[r["los"] for r in rows], name=f"TDL-{m}")
        tdl._extra["k1_db"] = t["k1_db"]
        tdl = tdl.scale_delays(100e-9 if delay_spread is None else delay_spread)
        if k_factor_db is not None:
            tdl = tdl.set_k_factor(k_factor_db)
        return tdl

    def _select(self, keep):
        for k in ("delays", "powers_db", "los"):
            setattr(self, k, getattr(self, k)[keep])

    def taps(self):
        """Merged taps: ``(delays_s, powers, ricean_k_lin)`` with LOS and diffuse
        rows at the same delay combined (K = 0 for Rayleigh taps)."""
        d = self.delays_s
        p = self.powers
        ud = np.unique(np.round(d, 15))
        pw, kk = np.zeros(ud.size), np.zeros(ud.size)
        for j, x in enumerate(ud):
            sel = np.isclose(d, x, atol=1e-15, rtol=0)
            spec = p[sel & self.los].sum()
            diff = p[sel & ~self.los].sum()
            pw[j] = spec + diff
            kk[j] = np.inf if diff == 0 else spec / diff
        return ud, pw, kk

    def channel(self, fc: float = 3.5e9, speed: float = 0.0, times=None, n_rx: int = 1,
                n_tx: int = 1, rx_corr=None, tx_corr=None, max_doppler: float | None = None,
                n_sinusoids: int = 32, rng=None):
        """Time-varying TDL channel (Sec. 7.7.2, MIMO extension Sec. 7.7.5.2).

        Rayleigh parts follow a classical (Jakes) Doppler spectrum with
        f_D = speed / lambda (or ``max_doppler`` Hz), generated as a sum of
        ``n_sinusoids`` sinusoids with random angles and phases per tap and
        antenna pair. The specular part of a Ricean tap rotates at
        f_S = 0.7 f_D with the same phase on all antenna pairs. ``rx_corr`` /
        ``tx_corr`` are optional correlation matrices applied as a Kronecker
        product, ``H = Rrx^(1/2) G Rtx^(1/2)^T`` (option 2 of Sec. 7.7.5.2;
        see :func:`exponential_correlation`); default is uncorrelated.

        Returns a :class:`~propagon.Channel` with ``coeff`` shape
        ``(T, n_rx, n_tx, n_taps)`` and unit mean total power per antenna pair.
        """
        from .simulation import Channel

        rng = np.random.default_rng(rng)
        t = np.zeros(1) if times is None else np.atleast_1d(np.asarray(times, float))
        fd = speed * fc / SPEED_OF_LIGHT if max_doppler is None else float(max_doppler)
        d, pw, kk = self.taps()
        L = d.size
        a = rng.uniform(-np.pi, np.pi, (L, n_rx, n_tx, n_sinusoids))
        ph = rng.uniform(-np.pi, np.pi, (L, n_rx, n_tx, n_sinusoids))
        g = np.zeros((t.size, n_rx, n_tx, L), dtype=complex)
        for i in range(L):
            arg = 2 * np.pi * fd * np.cos(a[i])[None] * t[:, None, None, None] + ph[i][None]
            g[..., i] = np.exp(1j * arg).sum(-1) / np.sqrt(n_sinusoids)
        if rx_corr is not None or tx_corr is not None:
            Rr = _sqrtm(np.eye(n_rx) if rx_corr is None else np.asarray(rx_corr))
            Rt = _sqrtm(np.eye(n_tx) if tx_corr is None else np.asarray(tx_corr))
            g = np.einsum("ab,tbcl,dc->tadl", Rr, g, Rt)
        k = np.where(np.isinf(kk), 1e300, kk)
        f_diff = np.where(np.isinf(kk), 0.0, 1.0 / (1.0 + k))
        f_spec = np.where(np.isinf(kk), 1.0, k / (1.0 + k))
        spec = np.exp(1j * (2 * np.pi * 0.7 * fd * t[:, None] + rng.uniform(-np.pi, np.pi, L)))
        coeff = np.sqrt(pw)[None, None, None] * (
            np.sqrt(f_diff)[None, None, None] * g
            + np.sqrt(f_spec)[None, None, None] * spec[:, None, None, :])
        delays = np.repeat(d[None], t.size, axis=0)
        k_db = self.k_factor_db()
        return Channel(coeff=coeff, delays=delays, fc=fc, times=t,
                       rx_positions=np.zeros((t.size, 3)), tx_position=np.zeros(3),
                       state="LOS" if self.is_los else "NLOS", los=self.is_los,
                       loss_db=np.zeros(t.size),
                       lsp={"DS": self.rms_delay_spread(), "K": k_db or 0.0},
                       path_info=dict(power=pw, ricean_k=kk, max_doppler=fd), name=self.name)


def exponential_correlation(n: int, rho: float) -> np.ndarray:
    """Exponential correlation matrix R_ij = rho^|i-j| for a uniform linear array.

    A common simple model (e.g. S. Loyka, IEEE Commun. Lett. 5(9), 2001) for
    the Kronecker option of Sec. 7.7.5.2; ``rho`` may be complex.
    """
    i = np.arange(n)
    diff = i[:, None] - i[None, :]
    r = np.abs(rho) ** np.abs(diff) * np.exp(1j * np.angle(rho) * diff)
    return r if np.iscomplexobj(rho) else r.real


def correlation_36104(n: int, a: complex) -> np.ndarray:
    """Antenna correlation matrix of TS 36.104 Annex B.5.1 (Tables B.5.1-1/2).

    ``R_ij = a^((j - i)^2 / (n - 1)^2)`` above the diagonal and its conjugate
    below, i.e. ``[[1, a], [a*, 1]]`` for two and
    ``[1, a^(1/9), a^(4/9), a]`` in the first row for four antennas.
    """
    if n == 1:
        return np.ones((1, 1))
    i = np.arange(n)
    e = ((i[None, :] - i[:, None]) / (n - 1)) ** 2
    a = complex(a)
    up = np.abs(a) ** e * np.exp(1j * np.angle(a) * e)
    R = np.where(i[None, :] >= i[:, None], up, up.conj().T)
    return R.real if a.imag == 0 else R


def lte_correlation(level: str, n_enb: int, n_ue: int, adjust: float = 0.0):
    """``(R_eNB, R_UE)`` for the low / medium / high correlation levels of
    TS 36.104 Table B.5.2-1 (alpha at the eNodeB, beta at the UE).

    Pass them to :meth:`TDL.channel` as ``tx_corr``/``rx_corr`` (downlink) or
    the other way round (uplink); the spatial correlation matrix is their
    Kronecker product. ``adjust`` applies the Annex B.5.2 positive
    semi-definite fix ``(R + a I) / (1 + a)`` to both.
    """
    c = tables()["lte"]["correlation"][level.lower()]
    Re, Ru = correlation_36104(n_enb, c["alpha"]), correlation_36104(n_ue, c["beta"])
    if adjust:
        Re = (Re + adjust * np.eye(n_enb)) / (1 + adjust)
        Ru = (Ru + adjust * np.eye(n_ue)) / (1 + adjust)
    return Re, Ru


def _sqrtm(R):
    w, V = np.linalg.eigh(R)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T


def cdl(model: str = "A", **kw) -> CDL:
    """Shortcut for :meth:`CDL.from_3gpp`."""
    return CDL.from_3gpp(model, **kw)


def tdl(model: str = "A", **kw) -> TDL:
    """Shortcut for :meth:`TDL.from_3gpp`."""
    return TDL.from_3gpp(model, **kw)
