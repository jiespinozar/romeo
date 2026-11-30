"""ROMEO: joint Gaia along-scan astrometry and radial velocities.

Public units: days (barycentric TCB internally), degrees, mas, mas/yr,
m/s, AU, solar masses and Jupiter masses. omega is the STELLAR argument
of periastron. Delta alpha* is east, Delta delta north; scan angle and
Omega are north through east. See README.md and Example.ipynb.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time
from numba import njit
from scipy import optimize, special, stats

__version__ = "0.4.0"
DAY = 86400.0
YEAR = 365.25
AU = 149597870700.0
G = 6.67430e-11
MSUN = 1.988409870698051e30
MJUP = 1.8981245973360505e27
MJUP_PER_MSUN = MSUN / MJUP
DEFAULT_TIME_REF = 2457936.875  # J2017.5 TCB, Gaia DR4
TCB_ORIGIN_JD = 2455197.5       # J2010.0 TCB, raw Gaia timestamps
TWO_PI = 2.0 * np.pi


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot serialize {type(obj).__name__}")


def _json_text(obj):
    return json.dumps(obj, default=_json_default, sort_keys=True, indent=2,
                      allow_nan=False)


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_json_text(obj) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _array(x, name):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite one-dimensional array.")
    return np.ascontiguousarray(a)


def _name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid instrument name {name!r}. Use letters, digits, _, - or .")
    return name


def versions():
    names = ["numpy", "scipy", "astropy", "numba", "dynesty", "pandas",
             "tqdm", "threadpoolctl"]
    return {"romeo": __version__, "python": sys.version.split()[0],
            **{name: importlib.metadata.version(name) for name in names}}


def relative_time(t, *, scale="TDB", time_ref=DEFAULT_TIME_REF, relative=False):
    """Convert already barycentric times to days since time_ref (JD TCB).

    This converts TDB/TCB scales. It does NOT compute a barycentric light-time
    correction for an uncorrected observatory time.
    """
    a = _array(t, "time")
    scale = scale.lower()
    if scale not in {"tdb", "tcb"}:
        raise ValueError("Supply barycentric TDB or TCB times explicitly.")
    if relative:
        if scale != "tcb":
            raise ValueError("Relative input times must already be in TCB days.")
        return a
    epoch = Time(float(time_ref), format="jd", scale="tcb")
    return np.asarray((Time(a, format="jd", scale=scale).tcb - epoch).to_value("day"))


@dataclass
class AstrometryData:
    """Canonical AL observations. t is relative TCB days; angles are radians."""
    t: np.ndarray
    y: np.ndarray
    yerr: np.ndarray
    scan_angle: np.ndarray
    parallax_factor: np.ndarray
    time_ref: float = DEFAULT_TIME_REF
    metadata: dict = field(default_factory=dict)
    audit: pd.DataFrame | None = field(default=None, repr=False)

    def __post_init__(self):
        for key in ("t", "y", "yerr", "scan_angle", "parallax_factor"):
            setattr(self, key, _array(getattr(self, key), key))
        n = len(self.t)
        if not n or any(len(getattr(self, k)) != n for k in
                        ("y", "yerr", "scan_angle", "parallax_factor")):
            raise ValueError("Astrometric arrays must have the same nonzero length.")
        if np.any(self.yerr <= 0):
            raise ValueError("Astrometric errors must be positive.")
        if not np.isfinite(self.time_ref):
            raise ValueError("time_ref must be finite JD TCB.")
        self.metadata = copy.deepcopy(self.metadata)

    def to_dict(self):
        return {k: getattr(self, k) for k in
                ("t", "y", "yerr", "scan_angle", "parallax_factor", "time_ref", "metadata")}

    def save(self, folder):
        """Save the prepared observations and original-CCD selection audit."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({k: getattr(self, k) for k in
                      ("t", "y", "yerr", "scan_angle", "parallax_factor")}).to_csv(
                          folder / "astrometry.csv", index=False)
        _write_json(folder / "metadata.json", {"time_ref": self.time_ref, **self.metadata})
        if self.audit is not None:
            self.audit.to_csv(folder / "ccd_selection.csv", index=False)


def read_gaia(path, *, source_id=None, format="dr4_prerelease",
              aggregate="transit", used_by_agis=True, drop_skymapper=True,
              clip_sigma=5.0, max_clip_iter=5, time_ref=DEFAULT_TIME_REF):
    """Read the 2026-06-26 Gaia DR4 pre-release VOTable, preserving an audit.

    Formal centroid errors are used once. Transit errors assume independent
    CCD noise. AGIS excess noise is metadata, never added to these errors.
    Clipping matches the median/error rule in the supplied Gaia-4 notebook.
    Use clip_sigma=None to disable clipping or aggregate='ccd' for CCD data.
    """
    if format != "dr4_prerelease":
        raise ValueError("Only the documented dr4_prerelease schema is currently supported.")
    if aggregate not in {"transit", "ccd"}:
        raise ValueError("aggregate must be 'transit' or 'ccd'.")
    if clip_sigma is not None and (not np.isfinite(clip_sigma) or clip_sigma <= 0):
        raise ValueError("clip_sigma must be positive or None.")
    if int(max_clip_iter) != max_clip_iter or max_clip_iter < 0:
        raise ValueError("max_clip_iter must be a nonnegative integer.")
    path = Path(path).expanduser().resolve()
    tab = Table.read(path, format="votable")
    required = {"source_id", "transit_id", "obs_time_tcb", "obs_time_bary_corr",
                "scan_pos_angle", "parallax_factor_al", "centroid_pos_al",
                "centroid_pos_error_al", "used_by_agis_al", "ra0", "dec0"}
    if required - set(tab.colnames):
        raise ValueError(f"Missing Gaia columns: {sorted(required - set(tab.colnames))}")
    ids = np.unique(tab["source_id"])
    if source_id is None:
        if len(ids) != 1:
            raise ValueError("This file has multiple sources: supply source_id.")
        source_id = int(ids[0])
    tab = tab[tab["source_id"] == int(source_id)]
    if not len(tab):
        raise ValueError(f"source_id={source_id} is absent.")
    if len(np.unique(tab["ra0"])) != 1 or len(np.unique(tab["dec0"])) != 1:
        raise ValueError("The source has inconsistent tangent-plane reference coordinates.")
    rows = []
    for row in tab:
        n = len(row["obs_time_tcb"])
        if n == 0:
            continue
        if n != 10:
            raise ValueError("Unexpected CCD array length; this reader expects SM + AF1..AF9.")
        arrays = {}
        for name in ("obs_time_tcb", "scan_pos_angle", "centroid_pos_al",
                     "centroid_pos_error_al", "used_by_agis_al"):
            a = np.ma.asarray(row[name])
            if len(a) != n:
                raise ValueError(f"Unexpected length in {name}.")
            arrays[name] = np.ma.filled(a.astype(float), np.nan)
        for c in range(n):
            obs_ns = arrays["obs_time_tcb"][c]
            t = ((obs_ns * 1e-9 + float(np.ma.filled(row["obs_time_bary_corr"], np.nan)) * 1e-9) / DAY
                 + (TCB_ORIGIN_JD - time_ref))
            rows.append({
                "transit_id": int(row["transit_id"]), "component_index": c,
                "t": t, "y": arrays["centroid_pos_al"][c],
                "yerr": arrays["centroid_pos_error_al"][c],
                "scan_angle": np.deg2rad(arrays["scan_pos_angle"][c]),
                "parallax_factor": float(np.ma.filled(row["parallax_factor_al"], np.nan)),
                "used_by_agis": bool(arrays["used_by_agis_al"][c] == 1),
            })
    audit = pd.DataFrame(rows)
    if audit.empty:
        raise ValueError("No CCD records.")
    finite = np.isfinite(audit[["t", "y", "yerr", "scan_angle", "parallax_factor"]]).all(axis=1)
    audit["reason"] = ""
    audit.loc[~finite | (audit.yerr <= 0), "reason"] = "invalid"
    if used_by_agis:
        audit.loc[(audit.reason == "") & ~audit.used_by_agis, "reason"] = "not_used_by_agis"
    if drop_skymapper:
        audit.loc[(audit.reason == "") & (audit.component_index == 0), "reason"] = "skymapper"
    preclip = int((audit.reason == "").sum())
    if clip_sigma is not None:
        for _ in range(int(max_clip_iter)):
            sub = audit.loc[audit.reason == ""]
            med = sub.groupby("transit_id").y.transform("median")
            bad = np.abs((sub.y - med) / sub.yerr) > clip_sigma
            if not bad.any():
                break
            audit.loc[sub.index[bad], "reason"] = "sigma_clip"
    audit["selected"] = audit.reason == ""
    d = audit.loc[audit.selected].copy()
    if d.empty:
        raise ValueError("No observations survive the configured selection.")
    if aggregate == "transit":
        averaged = []
        for tid, group in d.groupby("transit_id", sort=True):
            w = 1.0 / group.yerr.to_numpy() ** 2
            avg = lambda values: float(np.average(values, weights=w))
            averaged.append({
                "t": avg(group.t), "y": avg(group.y),
                "yerr": float(1.0 / np.sqrt(w.sum())),
                "scan_angle": np.arctan2(avg(np.sin(group.scan_angle)),
                                        avg(np.cos(group.scan_angle))),
                "parallax_factor": avg(group.parallax_factor),
                "transit_id": str(tid), "n_ccd": len(group),
            })
        prepared = pd.DataFrame(averaged).sort_values("t")
    else:
        prepared = d.sort_values("t")
    meta = {
        "source_id": str(source_id), "format": format, "raw_file": str(path),
        "raw_sha256": _sha256(path), "aggregate": aggregate,
        "used_by_agis": bool(used_by_agis), "drop_skymapper": bool(drop_skymapper),
        "clip_sigma": clip_sigma, "max_clip_iter": int(max_clip_iter),
        "ra0_deg": float(tab["ra0"][0]), "dec0_deg": float(tab["dec0"][0]),
        "input_transits": len(tab), "input_ccds": len(audit),
        "before_clipping": preclip, "selected_ccds": len(d),
        "n_observations": len(prepared), "time_scale": "TCB",
        "time_unit": "day", "angle_unit": "radian", "position_unit": "mas",
        "time_barycentric_correction_applied": True,
        "transit_ids": [str(v) for v in prepared.transit_id],
        "noise_assumption": "independent Gaussian observations; transit averages assume independent CCDs",
    }
    return AstrometryData(**{key: prepared[key].to_numpy() for key in
                             ("t", "y", "yerr", "scan_angle", "parallax_factor")},
                          time_ref=time_ref, metadata=meta, audit=audit)


def read_rvs(path, *, time_column="BJD_TDB", rv_column="RV_mps",
             error_column="RV_unc_mps", instrument_column="instrument"):
    """Return juliet-style t_rv/y_rv/yerr_rv dictionaries (no time conversion)."""
    df = pd.read_csv(path)
    required = [time_column, rv_column, error_column, instrument_column]
    if any(c not in df for c in required):
        raise ValueError(f"RV table needs columns {required}.")
    if df[required].isna().any().any():
        raise ValueError("RV table contains missing data; select valid rows explicitly.")
    t, y, err = {}, {}, {}
    for inst, group in df.groupby(instrument_column, sort=True):
        inst = _name(str(inst))
        t[inst] = _array(group[time_column], time_column)
        y[inst] = _array(group[rv_column], rv_column)
        err[inst] = _array(group[error_column], error_column)
        if np.any(err[inst] <= 0):
            raise ValueError("RV uncertainties must be positive.")
    return t, y, err


@njit(cache=True)
def _kepler_kernel(mean_anomaly, ecc):
    result = np.empty(len(mean_anomaly))
    for j in range(len(mean_anomaly)):
        m = (mean_anomaly[j] + np.pi) % (2.0 * np.pi) - np.pi
        lo, hi = -np.pi, np.pi
        x = m if ecc < 0.8 else m + 0.85 * ecc * np.sign(np.sin(m))
        for _ in range(100):
            f = x - ecc * np.sin(x) - m
            if f == 0.0:
                break
            if f > 0:
                hi = x
            else:
                lo = x
            step = f / (1.0 - ecc * np.cos(x))
            # Test convergence before rejecting a rounded Newton step at the
            # just-updated bracket endpoint. Otherwise a converged solution
            # can be sent back into dozens of unnecessary bisections.
            if abs(step) < 2e-15:
                break
            new = x - step
            if not lo < new < hi:
                new = (lo + hi) / 2.0
            if abs(new - x) < 2e-15:
                x = new
                break
            x = new
        result[j] = x
    return result


def solve_kepler(mean_anomaly, ecc):
    """Eccentric anomaly in radians, wrapped to [-pi, pi]."""
    if not np.isfinite(ecc) or not 0 <= ecc < 1:
        raise ValueError("Bound Keplerian orbits require 0 <= ecc < 1.")
    shape = np.shape(mean_anomaly)
    a = np.asarray(mean_anomaly, dtype=float).reshape(-1)
    if not np.all(np.isfinite(a)):
        raise ValueError("Mean anomaly must be finite.")
    return _kepler_kernel(np.ascontiguousarray(a), float(ecc)).reshape(shape)


def campbell_to_thiele_innes(alpha, inc, Omega, omega):
    """A,B,F,G in alpha's units; input angles in degrees. Omega is NOT folded."""
    i, node, w = np.deg2rad([inc, Omega, omega])
    ci, co, so, cw, sw = np.cos(i), np.cos(node), np.sin(node), np.cos(w), np.sin(w)
    return (alpha * (cw * co - sw * so * ci),
            alpha * (cw * so + sw * co * ci),
            -alpha * (sw * co + cw * so * ci),
            -alpha * (sw * so - cw * co * ci))


def orbital_coordinates(t, orbit):
    """Unit-semimajor-axis X,Y; t in relative TCB days."""
    E = solve_kepler(TWO_PI * np.asarray(t) / orbit["P"]
                     + np.deg2rad(orbit["Mref"]), orbit["ecc"])
    return np.cos(E) - orbit["ecc"], np.sqrt(1.0 - orbit["ecc"] ** 2) * np.sin(E)


def stellar_rv(t, orbit):
    """Primary-star radial velocity in m/s, positive receding."""
    X, Y = orbital_coordinates(t, orbit)
    den = 1.0 - orbit["ecc"] * (X + orbit["ecc"])
    w = np.deg2rad(orbit["omega"])
    return orbit["K"] * ((X / den + orbit["ecc"]) * np.cos(w) - Y / den * np.sin(w))


def stellar_sky_motion(t, orbit):
    """Photocentre displacement (east Delta alpha*, north Delta delta), mas."""
    X, Y = orbital_coordinates(t, orbit)
    A, B, F, H = campbell_to_thiele_innes(
        orbit["alpha_phot"], orbit["inc"], orbit["Omega"], orbit["omega"])
    return B * X + H * Y, A * X + F * Y


def project_al(east, north, scan_angle):
    return east * np.sin(scan_angle) + north * np.cos(scan_angle)


def astrometric_baseline(t, scan_angle, parallax_factor, physical):
    tau = np.asarray(t) / YEAR
    return project_al(physical["ra_off"] + physical["pmra"] * tau + 0.5*physical.get("accra", 0.)*tau**2,
                      physical["dec_off"] + physical["pmdec"] * tau + 0.5*physical.get("accdec", 0.)*tau**2,
                      scan_angle) + physical["parallax"] * np.asarray(parallax_factor)


@njit(cache=True)
def _transit_mean_anomaly(ecc, omega_rad, inc_rad):
    """M at minimum sky separation, stellar z away from observer > 0.

    For edge-on orbits f = pi/2 - omega. Newton refinement includes finite
    inclination. Tc is a geometric transit-center epoch: no light-time/TTV
    or apsidal-precession model is included.
    """
    if abs(np.sin(inc_rad)) < np.sin(np.deg2rad(60.0)):
        raise ValueError("Tc is restricted to transit-like inclinations (60--120 deg).")
    f = np.pi/2 - omega_rad
    s2 = np.sin(inc_rad)**2
    for _ in range(50):
        angle = f+omega_rad
        sn, cs = np.sin(angle), np.cos(angle)
        sf, cf = np.sin(f), np.cos(f)
        h = 1-s2*sn*sn
        g = ecc*sf*h - s2*sn*cs*(1+ecc*cf)
        dg = ecc*cf*h - ecc*sf*s2*sn*cs - s2*(cs*cs-sn*sn)*(1+ecc*cf)
        if abs(dg) < 1e-15:
            raise ValueError("No well-defined transit-center minimum for these elements.")
        step = g/dg
        f -= min(0.2, max(-0.2, step))
        if abs(step) < 1e-12:
            if dg <= 0 or np.sin(f+omega_rad) <= 0:
                raise ValueError("Tc did not locate the foreground transit minimum.")
            E = 2*np.arctan2(np.sqrt(1-ecc)*np.sin(f/2), np.sqrt(1+ecc)*np.cos(f/2))
            return E-ecc*np.sin(E)
    raise ValueError("Transit-center solve did not converge.")


def photometric_ephemeris_priors(*, period_days, sigma_period_days, epoch_bjd,
                                 sigma_epoch_days, epoch_scale="tdb", period_scale="tdb",
                                 time_ref=DEFAULT_TIME_REF):
    """Normalized P/Tc prior specs in ROMEO units from a photometric ephemeris.

    Returns {'P': ..., 'Tc': ...}, to suffix with _pN. Tc is relative TCB
    days; input epoch can explicitly be BJD_UTC. Periods must be uniform
    TDB or TCB days, never an interval spanning UTC leap seconds. Retain
    the published epoch; no pivot shift or hidden cycle-count covariance.
    Supply published P--Tc correlation separately to Dataset if available.
    """
    values = [period_days, sigma_period_days, epoch_bjd, sigma_epoch_days, time_ref]
    if not np.all(np.isfinite(values)) or min(period_days, sigma_period_days, sigma_epoch_days) <= 0:
        raise ValueError("Finite ephemeris values and positive period/errors are required.")
    if epoch_bjd < 1e6 or epoch_scale.lower() not in {"tdb", "tcb", "utc", "tt"}:
        raise ValueError("Use full barycentric JD and an explicit supported epoch scale.")
    if period_scale.lower() not in {"tdb", "tcb"}:
        raise ValueError("period_scale must be TDB or TCB (UTC is not a uniform clock).")
    factor = 1/(1-1.550519768e-8) if period_scale.lower() == "tdb" else 1.0
    tc = float((Time(epoch_bjd, format="jd", scale=epoch_scale.lower()).tcb
                - Time(time_ref, format="jd", scale="tcb")).to_value("day"))
    # TDB/TT/local UTC rates differ from TCB by LB to this precision.
    epoch_factor = 1.0 if epoch_scale.lower() == "tcb" else 1/(1-1.550519768e-8)
    return {"P": dict(distribution="truncatednormal", hyperparameters=[period_days*factor,
                       sigma_period_days*factor, 0.0, (period_days+100*sigma_period_days)*factor]),
            "Tc": dict(distribution="normal", hyperparameters=[tc, sigma_epoch_days*epoch_factor])}


# ---------- Priors and coordinate transformations ----------
@dataclass
class Prior:
    distribution: str
    hyperparameters: object

    @classmethod
    def parse(cls, item):
        if not isinstance(item, dict) or set(item) != {"distribution", "hyperparameters"}:
            raise ValueError("Each prior needs exactly 'distribution' and 'hyperparameters'.")
        kind = str(item["distribution"]).lower()
        kind = {"gaussian": "normal", "jeffreys": "loguniform"}.get(kind, kind)
        hp = np.asarray(item["hyperparameters"], dtype=float).reshape(-1)
        sizes = {"fixed": 1, "uniform": 2, "loguniform": 2, "normal": 2,
                 "truncatednormal": 4, "beta": 2}
        if kind not in sizes or len(hp) != sizes[kind] or not np.all(np.isfinite(hp)):
            raise ValueError(f"Invalid {kind!r} prior hyperparameters.")
        if kind in {"uniform", "loguniform"} and not hp[0] < hp[1]:
            raise ValueError("Prior lower bound must be below upper bound.")
        if kind == "loguniform" and hp[0] <= 0:
            raise ValueError("Log-uniform bounds must be positive.")
        if kind in {"normal", "truncatednormal"} and hp[1] <= 0:
            raise ValueError("Normal sigma must be positive.")
        if kind == "truncatednormal" and not hp[2] < hp[3]:
            raise ValueError("truncatednormal uses [mean, sigma, lower, upper].")
        if kind == "beta" and np.any(hp <= 0):
            raise ValueError("Beta shape parameters must be positive.")
        return cls(kind, float(hp[0]) if kind == "fixed" else hp.tolist())

    @property
    def fixed(self):
        return self.distribution == "fixed"

    @property
    def support(self):
        h, d = self.hyperparameters, self.distribution
        if self.fixed:
            return h, h
        if d in {"uniform", "loguniform"}:
            return h[0], h[1]
        if d == "truncatednormal":
            return h[2], h[3]
        if d == "beta":
            return 0., 1.
        return -np.inf, np.inf

    def ppf(self, u):
        if self.fixed:
            return self.hyperparameters
        h, d = self.hyperparameters, self.distribution
        u = np.clip(u, 1e-15, 1 - 1e-15)
        if d == "uniform":
            return h[0] + (h[1] - h[0]) * u
        if d == "loguniform":
            return np.exp(np.log(h[0]) + np.log(h[1] / h[0]) * u)
        if d == "normal":
            return h[0] + h[1] * special.ndtri(u)
        if d == "truncatednormal":
            return stats.truncnorm.ppf(u, (h[2]-h[0])/h[1], (h[3]-h[0])/h[1],
                                       loc=h[0], scale=h[1])
        return stats.beta.ppf(u, h[0], h[1])

    def to_dict(self):
        return {"distribution": self.distribution, "hyperparameters": self.hyperparameters}


def generate_priors(names, distributions, hyperparameters):
    """Convenience equivalent of juliet's prior-dictionary construction."""
    if not len(names) == len(distributions) == len(hyperparameters) or len(set(names)) != len(names):
        raise ValueError("Prior lists must have equal length and unique names.")
    return {name: Prior.parse({"distribution": dist, "hyperparameters": hp}).to_dict()
            for name, dist, hp in zip(names, distributions, hyperparameters)}


class ParameterSpace:
    """Validated independent coordinates, normalized priors and transformations.

    Square-root eccentricity pairs with two free Uniform(-r,r) priors are
    interpreted as ONE normalized uniform disk of radius r <= 1.
    This gives Uniform(e in [0,r**2]) and Uniform(omega).
    With one coordinate fixed, the other Uniform is normalized on the
    intersection of its interval with the unit disk. Other coupled priors
    should be expressed using direct ecc/omega for this version.
    """
    orbital_keys = {"P", "Tp", "Tc", "Mref", "phi", "ecc", "omega", "secosomega",
                    "sesinomega", "inc", "cosi", "Omega", "K", "a_star",
                    "alpha_star", "mp", "q", "flux_ratio"}

    def __init__(self, priors, rv_instruments=(), ast_instruments=(), ephemeris_correlations=None,
                 astrometric_planets=None):
        if not isinstance(priors, dict):
            raise TypeError("priors must be a juliet-style dictionary.")
        self.priors = {str(k): Prior.parse(v) for k, v in priors.items()}
        self.rv_instruments = tuple(rv_instruments)
        self.ast_instruments = tuple(ast_instruments)
        self.planets = sorted([int(m.group(1)) for k in self.priors
                               if (m := re.fullmatch(r"P_p([1-9]\d*)", k))])
        self.astrometric_planets = _astrometric_selection(
            astrometric_planets, self.planets, bool(self.ast_instruments))
        if not self.rv_instruments and set(self.planets) - set(self.astrometric_planets):
            raise ValueError("An orbit excluded from astrometry requires RV observations.")
        self.blocks, self.disk_pairs, self.disk_sections = {}, [], []
        self.added_defaults = []
        allowed = {"parallax", "pmra", "pmdec", "ra_off", "dec_off", "Mstar",
                   "rv_slope", "rv_quad", "accra", "accdec"}
        allowed |= {f"{prefix}_{inst}" for prefix in ("mu", "sigma_w") for inst in self.rv_instruments}
        allowed |= {f"sigma_w_{inst}" for inst in self.ast_instruments}
        for k in list(self.priors):
            if k in allowed:
                continue
            match = re.fullmatch(r"(.+)_p([1-9]\d*)", k)
            if match:
                if match.group(1) not in self.orbital_keys or int(match.group(2)) not in self.planets:
                    raise ValueError(f"Unknown or orphan orbital parameter: {k}")
            elif k not in allowed:
                raise ValueError(f"Unknown/unused parameter: {k}")
        if not self.ast_instruments and any(k in self.priors for k in
                                            ("pmra", "pmdec", "ra_off", "dec_off", "accra", "accdec")):
            raise ValueError("Astrometric baseline parameters require astrometric observations.")
        if not self.rv_instruments and any(k in self.priors for k in ("rv_slope", "rv_quad")):
            raise ValueError("RV trends require RV data.")
        for inst in self.rv_instruments:
            self._require(f"mu_{inst}")
        for inst in self.rv_instruments + self.ast_instruments:
            self._default(f"sigma_w_{inst}", 0.)
        if self.ast_instruments:
            for k in ("parallax", "pmra", "pmdec", "ra_off", "dec_off"):
                self._require(k)
        mass_modes = False
        luminous_requested = False
        for p in self.planets:
            suffix = f"_p{p}"
            present = {k[:-len(suffix)] for k in self.priors if k.endswith(suffix)}
            direct = bool(present & {"ecc", "omega"})
            sqrt_pair = bool(present & {"secosomega", "sesinomega"})
            if direct == sqrt_pair:
                raise ValueError(f"p{p}: supply ecc/omega OR secosomega/sesinomega.")
            if direct:
                self._require(f"ecc{suffix}")
                self._require(f"omega{suffix}")
                eccentricity = "direct"
            else:
                for k in ("secosomega", "sesinomega"):
                    self._require(k + suffix)
                eccentricity = "sqrt"
                self._configure_disk(p)
            phase = self._one(present, ("Tp", "Tc", "Mref", "phi"), f"p{p} phase")
            if p not in self.astrometric_planets and not present & {"inc", "cosi"}:
                self._default("inc" + suffix, 90.)
                present.add("inc")
            inc = self._one(present, ("inc", "cosi"), f"p{p} inclination")
            if p not in self.astrometric_planets:
                self._default("Omega" + suffix, 0.)
            else:
                self._require("Omega" + suffix)
            amplitude = self._one(present, ("K", "a_star", "alpha_star", "mp", "q"),
                                  f"p{p} amplitude")
            mass_modes |= amplitude in {"mp", "q"}
            self._default("flux_ratio" + suffix, 0.)
            f = self.priors["flux_ratio" + suffix]
            luminous = not (f.fixed and f.hyperparameters == 0)
            luminous_requested |= luminous
            if luminous and amplitude not in {"mp", "q"}:
                raise ValueError("Nonzero/free flux_ratio requires the mp or q mode with Mstar.")
            if amplitude in {"mp", "q"}:
                self._require("Mstar")
            if amplitude == "alpha_star":
                self._require("parallax")
            ip = self.priors[inc + suffix]
            if amplitude == "K" and ip.fixed and (
                (inc == "inc" and ip.hyperparameters in (0, 180)) or
                (inc == "cosi" and abs(ip.hyperparameters) == 1)):
                raise ValueError("K cannot parameterize an exactly face-on orbit; use a_star/alpha_star.")
            self.blocks[p] = dict(eccentricity=eccentricity, phase=phase,
                                  inclination=inc, amplitude=amplitude)
        if "Mstar" in self.priors and not mass_modes:
            raise ValueError("Mstar is unused in the geometric mode. Supply it after the fit instead.")
        if luminous_requested and len(self.planets) != 1:
            raise ValueError("Luminous photocentre mode currently supports one companion only.")
        if not self.ast_instruments and "parallax" in self.priors and not any(
                b["amplitude"] == "alpha_star" for b in self.blocks.values()):
            raise ValueError("Parallax is unused in this RV-only configuration.")
        self._validate_domains()
        self.free_names = sorted(k for k, v in self.priors.items() if not v.fixed)
        self.fixed_values = {k: v.hyperparameters for k, v in self.priors.items() if v.fixed}
        self.ndim = len(self.free_names)
        self._indices = {k: j for j, k in enumerate(self.free_names)}
        self.periodic = [self._indices[k] for h, k, r in self.disk_pairs]
        for name in self.free_names:
            base = name.split("_p")[0]
            prior = self.priors[name]
            if base in {"omega", "Omega", "Mref", "phi"} and prior.distribution == "uniform":
                lo, hi = prior.support
                if np.isclose(hi-lo, 360.):
                    self.periodic.append(self._indices[name])

        self.ephemeris_correlations = {str(k): float(v) for k, v in (ephemeris_correlations or {}).items()}
        for planet, rho in self.ephemeris_correlations.items():
            pkey, tkey = f"P_p{planet}", f"Tc_p{planet}"
            if (pkey not in self.free_names or tkey not in self.free_names
                    or self.priors[pkey].distribution not in {"normal", "truncatednormal"}
                    or self.priors[tkey].distribution != "normal" or not abs(rho) < 1):
                raise ValueError("P--Tc correlation needs free Gaussian P and Tc coordinates and |rho|<1.")
        # Prepare the immutable sampling layout once. In particular, scalar
        # scipy.stats dispatch and truncated-normal bound processing need not
        # be repeated for every slice proposal.
        self._prepare_prior_transform()

    def _prepare_prior_transform(self):
        replaced = {k for h, k, r in self.disk_pairs} | {h for h, k, r in self.disk_pairs}
        replaced |= {k for k, lo, hi in self.disk_sections}
        self._prior_groups = {}
        for kind in ("uniform", "loguniform", "normal", "truncatednormal", "beta"):
            names = [k for k in self.free_names if k not in replaced and self.priors[k].distribution == kind]
            if not names:
                continue
            idx = np.array([self._indices[k] for k in names], dtype=int)
            hp = np.array([self.priors[k].hyperparameters for k in names], dtype=float).T
            if kind == "uniform":
                args = (hp[0], hp[1]-hp[0])
            elif kind == "loguniform":
                args = (np.log(hp[0]), np.log(hp[1]/hp[0]))
            elif kind == "truncatednormal":
                a, b = (hp[2]-hp[0])/hp[1], (hp[3]-hp[0])/hp[1]
                args = (hp[0], hp[1], special.log_ndtr(a), special.log_ndtr(b),
                        special.log_ndtr(-a), special.log_ndtr(-b))
            else:
                args = tuple(hp)
            self._prior_groups[kind] = (idx, args)

    def _require(self, name):
        if name not in self.priors:
            raise ValueError(f"Missing prior or fixed value for {name}.")

    def _default(self, name, value):
        if name not in self.priors:
            self.priors[name] = Prior("fixed", float(value))
            self.added_defaults.append(name)

    @staticmethod
    def _one(present, choices, description):
        found = present & set(choices)
        if len(found) != 1:
            raise ValueError(f"{description}: choose exactly one of {choices}, found {sorted(found)}.")
        return found.pop()

    def _configure_disk(self, p):
        names = (f"secosomega_p{p}", f"sesinomega_p{p}")
        a, b = (self.priors[k] for k in names)
        if a.fixed and b.fixed:
            if a.hyperparameters**2 + b.hyperparameters**2 >= 1:
                raise ValueError("Fixed sqrt-e pair lies outside the bound-orbit disk.")
        elif not a.fixed and not b.fixed:
            if a.distribution != "uniform" or b.distribution != "uniform":
                raise ValueError("Two free sqrt-e coordinates require symmetric Uniform priors.")
            lo, r = a.support
            if not (0 < r <= 1 and np.isclose(lo, -r)
                    and np.allclose(a.support, b.support)):
                raise ValueError("Use matching Uniform[-r,r] sqrt-e priors with 0 < r <= 1.")
            self.disk_pairs.append((names[0], names[1], r))
        else:
            free, fixed = (b, a) if a.fixed else (a, b)
            name = names[1] if a.fixed else names[0]
            if free.distribution != "uniform" or abs(fixed.hyperparameters) >= 1:
                raise ValueError("A partly fixed sqrt-e pair requires a valid fixed coordinate and a Uniform.")
            radius = np.sqrt(1 - fixed.hyperparameters**2)
            lo, hi = max(free.support[0], -radius), min(free.support[1], radius)
            if not lo < hi:
                raise ValueError("Empty conditional sqrt-e prior.")
            self.disk_sections.append((name, lo, hi))

    def _validate_domains(self):
        for name, prior in self.priors.items():
            base = name.split("_p")[0]
            lo, hi = prior.support
            positive = base in {"P", "a_star", "alpha_star", "mp", "q", "Mstar", "parallax"}
            nonnegative = base in {"K", "flux_ratio"} or name.startswith("sigma_w_")
            if positive and (lo < 0 or (prior.fixed and lo <= 0)):
                raise ValueError(f"{name}: use a positive, bounded/truncated prior.")
            if nonnegative and lo < 0:
                raise ValueError(f"{name}: prior must be nonnegative.")
            if base == "ecc" and (lo < 0 or hi > 1 or (prior.fixed and hi >= 1)):
                raise ValueError("ecc prior must have support in [0,1).")
            if base == "inc" and not (lo >= 0 and hi <= 180):
                raise ValueError("inc is in degrees with support [0,180].")
            if base == "cosi" and not (lo >= -1 and hi <= 1):
                raise ValueError("cosi must have support [-1,1].")

    def prior_transform(self, u):
        u = np.asarray(u, dtype=float)
        if u.shape != (self.ndim,) or np.any((u < 0) | (u > 1)) or not np.all(np.isfinite(u)):
            raise ValueError("Unit-cube coordinate has invalid shape or values.")
        clipped = np.clip(u, 1e-15, 1-1e-15)
        theta = np.empty(self.ndim)
        for kind, (idx, args) in self._prior_groups.items():
            q = clipped[idx]
            if kind == "uniform":
                value = args[0] + args[1]*q
            elif kind == "loguniform":
                value = np.exp(args[0] + args[1]*q)
            elif kind == "normal":
                value = args[0] + args[1]*special.ndtri(q)
            elif kind == "truncatednormal":
                # Weighted endpoint CDFs, evaluated on both tails in log space.
                # Unlike subtraction of near-unit CDFs this also handles narrow
                # intervals and remote tails without changing the prior support.
                mu, sig, la, lb, sa, sb = args
                lq, l1q = np.log(q), np.log1p(-q)
                lcdf = np.logaddexp(l1q+la, lq+lb)
                lsf = np.logaddexp(l1q+sa, lq+sb)
                z = np.where(lcdf < -np.log(2.), special.ndtri_exp(lcdf), -special.ndtri_exp(lsf))
                value = mu + sig*z
            else:
                value = special.betaincinv(args[0], args[1], q)
            theta[idx] = value
        for h, k, radius in self.disk_pairs:
            ih, ik = self._indices[h], self._indices[k]
            r = radius * np.sqrt(np.clip(u[ih], 1e-15, 1-1e-15))
            angle = TWO_PI * u[ik]
            theta[ih], theta[ik] = r*np.cos(angle), r*np.sin(angle)
        for name, lo, hi in self.disk_sections:
            i = self._indices[name]
            theta[i] = lo + (hi-lo)*np.clip(u[i], 1e-15, 1-1e-15)
        for planet, rho in self.ephemeris_correlations.items():
            ip, it = self._indices[f"P_p{planet}"], self._indices[f"Tc_p{planet}"]
            pm, sigp = self.priors[f"P_p{planet}"].hyperparameters[:2]
            tm, sigt = self.priors[f"Tc_p{planet}"].hyperparameters
            theta[it] = tm + sigt*(rho*(theta[ip]-pm)/sigp + np.sqrt(1-rho*rho)*special.ndtri(np.clip(u[it],1e-15,1-1e-15)))
        return theta

    def unpack(self, theta):
        if isinstance(theta, dict):
            missing = set(self.free_names) - set(theta)
            if missing:
                raise ValueError(f"Missing free parameters: {sorted(missing)}")
            values = {**self.fixed_values, **{k: float(theta[k]) for k in self.free_names}}
            for k, v in self.fixed_values.items():
                if k in theta and not np.isclose(theta[k], v, rtol=0, atol=1e-12):
                    raise ValueError(f"{k} is fixed at {v}; create a new dataset to change it.")
        else:
            theta = np.asarray(theta, dtype=float)
            if theta.shape != (self.ndim,):
                raise ValueError(f"Expected {self.ndim} free coordinates.")
            values = {**self.fixed_values, **dict(zip(self.free_names, theta))}
        if not np.all(np.isfinite(list(values.values()))):
            raise ValueError("Parameters must be finite.")
        return values

    def to_physical(self, theta, *, derived=True):
        """Return a canonical shared orbit for every companion; no prior density added."""
        v = self.unpack(theta)
        physical = {k: float(v.get(k, 0.)) for k in
                    ("parallax", "pmra", "pmdec", "ra_off", "dec_off", "rv_slope", "rv_quad", "accra", "accdec")}
        if "parallax" in v and v["parallax"] <= 0:
            raise ValueError("parallax must be positive.")
        physical["orbits"], physical["input"] = {}, v
        for p, block in self.blocks.items():
            s = f"_p{p}"
            period = v["P"+s]
            if block["eccentricity"] == "direct":
                ecc, w = v["ecc"+s], v["omega"+s] % 360.
            else:
                h, k = v["secosomega"+s], v["sesinomega"+s]
                ecc = h*h + k*k
                w = np.rad2deg(np.arctan2(k, h)) % 360. if ecc != 0 else 0.
            if not (period > 0 and 0 <= ecc < 1):
                raise ValueError("Invalid period or eccentricity.")
            if block["inclination"] == "inc":
                inc = v["inc"+s]
            else:
                c = v["cosi"+s]
                if abs(c) > 1:
                    raise ValueError("Invalid cosi.")
                inc = np.rad2deg(np.arccos(c))
            if not 0 <= inc <= 180:
                raise ValueError("Invalid inclination.")
            phase = block["phase"]
            val = v[phase+s]
            Mref = (val if phase == "Mref" else val-w if phase == "phi"
                    else -360.*val/period) % 360.
            if phase == "Tc":
                Mc = _transit_mean_anomaly(ecc, np.deg2rad(w), np.deg2rad(inc))
                Mref = (np.rad2deg(Mc)-360.*val/period) % 360.
            sini = np.sin(np.deg2rad(inc))
            factor = TWO_PI * AU * sini / (period*DAY*np.sqrt(1-ecc*ecc))
            amp = block["amplitude"]
            a, q, mpj = None, None, None
            if amp == "K":
                if factor <= 1e-12:
                    raise ValueError("K parameterization is singular at a face-on orbit.")
                a = v["K"+s]/factor
            elif amp == "a_star":
                a = v["a_star"+s]
            elif amp == "alpha_star":
                a = v["alpha_star"+s]/v["parallax"]
            else:
                star = v["Mstar"]
                q = v["q"+s] if amp == "q" else v["mp"+s]/MJUP_PER_MSUN/star
                if star <= 0 or q <= 0:
                    raise ValueError("Masses and mass ratio must be positive.")
                mpj = q*star*MJUP_PER_MSUN
                a_rel = (G*MSUN*star*(1+q)*(period*DAY/TWO_PI)**2)**(1/3)/AU
                a = a_rel*q/(1+q)
            if a < 0:
                raise ValueError("Orbit amplitude must be nonnegative.")
            f = v["flux_ratio"+s]
            if f < 0:
                raise ValueError("Flux ratio must be nonnegative.")
            alpha = a*v["parallax"] if "parallax" in v else np.nan
            phot = alpha if f == 0 else alpha*(1 - f/(1+f)*(1+q)/q)
            if not derived:
                # Sampling needs the orbit and projected coefficients, not mass
                # functions or every alternative coordinate used by reports.
                node = v["Omega"+s] % 360.
                A, B, F, H = campbell_to_thiele_innes(phot, inc, node, w)
                physical["orbits"][p] = dict(P=period, Mref=Mref, ecc=ecc,
                    omega=w, inc=inc, Omega=node, K=a*factor, alpha_phot=phot,
                    A=A, B=B, F=F, G=H)
                continue
            orbit = dict(P=period, Mref=Mref, phi=(Mref+w)%360, ecc=ecc, omega=w,
                         inc=inc, cosi=np.cos(np.deg2rad(inc)), Omega=v["Omega"+s]%360,
                         a_star=a, K=a*factor, alpha_star=alpha, alpha_phot=phot,
                         flux_ratio=f, secosomega=np.sqrt(ecc)*np.cos(np.deg2rad(w)),
                         sesinomega=np.sqrt(ecc)*np.sin(np.deg2rad(w)),
                         ecosomega=ecc*np.cos(np.deg2rad(w)),
                         esinomega=ecc*np.sin(np.deg2rad(w)),
                         Tp=val if phase == "Tp" else ((-Mref)%360)*period/360,
                         mass_function=4*np.pi**2*(a*AU)**3/(G*(period*DAY)**2)/MSUN)
            if q is not None:
                orbit.update(q=q, mp=mpj, a_rel=a_rel)
            A, B, F, H = campbell_to_thiele_innes(phot, inc, orbit["Omega"], w)
            orbit.update(A=A, B=B, F=F, G=H)
            physical["orbits"][p] = orbit
        return physical

    def describe(self):
        rows = []
        for k, p in self.priors.items():
            rows.append(dict(parameter=k, distribution=p.distribution,
                             hyperparameters=p.hyperparameters, sampled=not p.fixed,
                             automatic_default=k in self.added_defaults))
        return pd.DataFrame(rows)

    def to_dict(self):
        return {k: v.to_dict() for k, v in self.priors.items()}


# ---------- Dataset, shared forward model and likelihood ----------
def _astrometric_selection(selection, planets, has_astrometry):
    """Canonical integer planet IDs; None preserves the all-planets model."""
    if selection is None:
        return tuple(planets) if has_astrometry else ()
    if not isinstance(selection, (list, tuple, np.ndarray)):
        raise TypeError("astrometric_planets must be None or a list of integer planet IDs.")
    if isinstance(selection, np.ndarray) and selection.ndim != 1:
        raise ValueError("astrometric_planets must be one-dimensional.")
    if any(isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer))
           for p in selection):
        raise TypeError("astrometric_planets uses integer IDs such as [2, 3], not labels or booleans.")
    ids = tuple(sorted(int(p) for p in selection))
    if len(set(ids)) != len(ids) or set(ids) - set(planets):
        raise ValueError("astrometric_planets contains duplicate or unknown planet IDs.")
    if ids and not has_astrometry:
        raise ValueError("Selected astrometric planets require astrometric observations.")
    return ids


@dataclass
class RVData:
    t: np.ndarray
    y: np.ndarray
    yerr: np.ndarray

    def __post_init__(self):
        for k in ("t", "y", "yerr"):
            setattr(self, k, _array(getattr(self, k), k))
        if not len(self.t) or not len(self.t) == len(self.y) == len(self.yerr):
            raise ValueError("RV arrays need the same nonzero length.")
        if np.any(self.yerr <= 0):
            raise ValueError("RV errors must be positive.")

    def to_dict(self):
        return dict(t=self.t, y=self.y, yerr=self.yerr)


class Dataset:
    """All planets contribute to RVs; astrometric_planets selects AL/sky signals.

    None includes all planets (backward compatible), [] keeps the astrometric
    baseline only, and [2, 3] includes exactly those planet IDs in astrometry.
    Selection is part of the saved model and its fingerprint.
    """
    def __init__(self, *, priors, t_rv=None, y_rv=None, yerr_rv=None,
                 astrometry=None, rvtimedef="TDB", time_ref=None,
                 times_are_relative=False, out_folder=None, ephemeris_correlations=None,
                 astrometric_planets=None, rv_trend_epoch=None):
        t_rv, y_rv, yerr_rv = t_rv or {}, y_rv or {}, yerr_rv or {}
        if not set(t_rv) == set(y_rv) == set(yerr_rv):
            raise ValueError("RV dictionaries must have identical instrument keys.")
        self.astrometry = {}
        for inst, data in (astrometry or {}).items():
            _name(inst)
            self.astrometry[inst] = copy.deepcopy(
                data if isinstance(data, AstrometryData) else AstrometryData(**data))
        if set(t_rv) & set(self.astrometry):
            raise ValueError("Use distinct RV and astrometric instrument names (jitter units differ).")
        refs = [a.time_ref for a in self.astrometry.values()]
        self.time_ref = float(time_ref if time_ref is not None else refs[0] if refs else DEFAULT_TIME_REF)
        # Independent trend pivot (absolute JD TCB); orbital phases still use time_ref.
        self.rv_trend_epoch = float(self.time_ref if rv_trend_epoch is None else rv_trend_epoch)
        if not np.isfinite(self.rv_trend_epoch):
            raise ValueError("rv_trend_epoch must be a finite absolute JD TCB.")
        if any(abs(r-self.time_ref) > 1e-9 for r in refs):
            raise ValueError("All astrometry and orbital parameters must use the same time_ref.")
        origins = {(a.metadata["ra0_deg"], a.metadata["dec0_deg"]) for a in
                   self.astrometry.values() if "ra0_deg" in a.metadata and "dec0_deg" in a.metadata}
        if len(origins) > 1:
            raise ValueError("Astrometric datasets must share their tangent-plane origin.")
        self.rv = {}
        for inst in sorted(t_rv):
            _name(inst)
            scale = rvtimedef[inst] if isinstance(rvtimedef, dict) else rvtimedef
            if not times_are_relative and np.any(np.asarray(t_rv[inst]) < 1000000):
                raise ValueError("Supply full barycentric JD, or explicit relative TCB days.")
            self.rv[inst] = RVData(relative_time(t_rv[inst], scale=scale,
                                               time_ref=self.time_ref, relative=times_are_relative),
                                   np.array(y_rv[inst], copy=True), np.array(yerr_rv[inst], copy=True))
        if not self.rv and not self.astrometry:
            raise ValueError("Supply at least one RV or astrometric dataset.")
        self.parameter_space = ParameterSpace(priors, self.rv, self.astrometry,
            ephemeris_correlations, astrometric_planets=astrometric_planets)
        self.astrometric_planets = self.parameter_space.astrometric_planets
        self.priors = self.parameter_space.to_dict()
        self.out_folder = str(Path(out_folder).expanduser().resolve()) if out_folder else None
        self.model = JointModel(self)
        self.likelihood = Likelihood(self)

    @property
    def ndim(self):
        return self.parameter_space.ndim

    @property
    def ndata(self):
        return sum(len(x.t) for x in [*self.rv.values(), *self.astrometry.values()])

    def summary(self):
        info = {
            "n_planets": len(self.parameter_space.planets), "n_free": self.ndim,
            "n_fixed": len(self.parameter_space.fixed_values), "n_observations": self.ndata,
            "RV_instruments": {k: len(v.t) for k, v in self.rv.items()},
            "AL_instruments": {k: len(v.t) for k, v in self.astrometry.items()},
            "astrometric_planets": list(self.astrometric_planets),
            "time_ref_JD_TCB": self.time_ref,
            "parameterizations": self.parameter_space.blocks,
        }
        print(_json_text(info))
        return self.parameter_space.describe()

    def validate(self):
        # Physical centre of the normalized prior: a wiring check, not a fit.
        theta = self.parameter_space.prior_transform(np.full(self.ndim, 0.5))
        value = self.likelihood.loglike(theta)
        if not np.isfinite(value):
            raise ValueError("Prior centre produces a nonfinite likelihood. Inspect parameter choices.")
        return {"ndim": self.ndim, "ndata": self.ndata, "loglike_at_prior_centre": value}

    def fit(self, sampler="dynamic_dynesty", **kwargs):
        if sampler != "dynamic_dynesty":
            raise ValueError("This release supports sampler='dynamic_dynesty'.")
        return DynestyRunner(self).run(**kwargs)

    def parallel_check(self, nthreads=2, seed=1, npoints=8):
        """Compare serial/process likelihoods WITHOUT initializing any sampler."""
        from dynesty.pool import Pool
        rng = np.random.default_rng(seed)
        points = [self.parameter_space.prior_transform(u)
                  for u in rng.uniform(0.05, .95, (npoints, self.ndim))]
        serial = np.array([self.likelihood.loglike(p) for p in points])
        with _parallel_environment():
            with Pool(_nthreads(nthreads), self.likelihood.loglike,
                      self.parameter_space.prior_transform) as pool:
                parallel = np.asarray(pool.map(pool.loglike, points))
        if not np.allclose(serial, parallel, rtol=1e-12, atol=1e-9):
            raise RuntimeError("Serial and parallel likelihood evaluations differ.")
        return {"npoints": npoints, "nthreads": nthreads,
                "max_abs_difference": float(np.max(np.abs(serial-parallel))),
                "finite": bool(np.all(np.isfinite(serial)))}

    def to_dict(self):
        return {"priors": self.parameter_space.to_dict(), "time_ref": self.time_ref,
                "rv": {k: v.to_dict() for k, v in self.rv.items()},
                "astrometry": {k: v.to_dict() for k, v in self.astrometry.items()},
                **({"rv_trend_epoch": self.rv_trend_epoch}
                   if self.rv_trend_epoch != self.time_ref else {}),
                # Omit the legacy all-planets default to preserve old file hashes.
                **({"astrometric_planets": list(self.astrometric_planets)}
                   if self.astrometric_planets != (tuple(self.parameter_space.planets)
                       if self.astrometry else ()) else {}),
                **({"ephemeris_correlations": self.parameter_space.ephemeris_correlations}
                   if self.parameter_space.ephemeris_correlations else {})}

    @classmethod
    def from_dict(cls, obj, out_folder=None):
        rv = obj["rv"]
        return cls(priors=obj["priors"], time_ref=obj["time_ref"],
                   t_rv={k: d["t"] for k, d in rv.items()},
                   y_rv={k: d["y"] for k, d in rv.items()},
                   yerr_rv={k: d["yerr"] for k, d in rv.items()},
                   rvtimedef="TCB", times_are_relative=True,
                   astrometry=obj["astrometry"], out_folder=out_folder,
                   ephemeris_correlations=obj.get("ephemeris_correlations"),
                   astrometric_planets=obj.get("astrometric_planets"),
                   rv_trend_epoch=obj.get("rv_trend_epoch"))

    def fingerprint(self):
        return hashlib.sha256(_json_text(self.to_dict()).encode()).hexdigest()

    def save(self, folder=None):
        folder = Path(folder or self.out_folder or "")
        if not folder.is_absolute():
            folder = folder.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        _write_json(folder / "dataset.json", self.to_dict())
        for inst, data in self.astrometry.items():
            if data.audit is not None:
                data.audit.to_csv(folder / f"ccd_selection_{inst}.csv", index=False)


def load(**kwargs):
    """Construct a Dataset using a juliet-like interface."""
    return Dataset(**kwargs)


@njit(cache=True)
def _observed_orbit_kernel(t_rv,t_ast,sn,cs,orbital,astrometric_mask):
    t=np.concatenate((t_rv,t_ast)); nr=len(t_rv)
    rv=np.zeros(nr); ast=np.zeros(len(t_ast))
    for planet_index in range(len(orbital)):
        p = orbital[planet_index]
        P,M,e,K,w,A,B,F,H=p
        # RV-only planets never solve Kepler's equation at the AL epochs.
        times = t if astrometric_mask[planet_index] else t_rv
        E=_kepler_kernel(2*np.pi*times/P+M,e)
        root=np.sqrt(1-e*e); cw,sw=np.cos(w),np.sin(w)
        for j in range(len(times)):
            ce,se=np.cos(E[j]),np.sin(E[j]); X,Y=ce-e,root*se
            if j<nr:
                den=1-e*ce
                rv[j]+=K*((X/den+e)*cw-Y/den*sw)
            else:
                k=j-nr
                ast[k]+=(B*X+H*Y)*sn[k]+(A*X+F*Y)*cs[k]
    return rv,ast


class JointModel:
    def __init__(self, dataset):
        self.dataset = dataset
        self._rv_times = np.concatenate([d.t for d in dataset.rv.values()]) if dataset.rv else np.empty(0)
        self._ast_times = np.concatenate([d.t for d in dataset.astrometry.values()]) if dataset.astrometry else np.empty(0)
        psi = np.concatenate([d.scan_angle for d in dataset.astrometry.values()]) if dataset.astrometry else np.empty(0)
        self._sin_scan, self._cos_scan = np.sin(psi), np.cos(psi)
        self._astrometric_mask = np.asarray([p in dataset.astrometric_planets
            for p in dataset.parameter_space.planets], dtype=np.bool_)

    def observed(self, physical):
        """Batched compiled signals at the Dataset's immutable observation geometry.

        Plot/evaluate APIs retain the component-aware reference implementation.
        Construct a new Dataset if observation times or scan geometry change.
        """
        orbital = np.asarray([[o["P"], np.deg2rad(o["Mref"]), o["ecc"], o["K"], np.deg2rad(o["omega"]),
                    *((o["A"], o["B"], o["F"], o["G"]) if p in self.dataset.astrometric_planets
                      else (0., 0., 0., 0.))]
                    for p, o in physical["orbits"].items()]).reshape(-1,9)
        rv, ast = _observed_orbit_kernel(self._rv_times, self._ast_times,
            self._sin_scan, self._cos_scan, orbital, self._astrometric_mask)
        out_rv, out_ast, start = {}, {}, 0
        for inst, data in self.dataset.rv.items():
            stop = start+len(data.t)
            out_rv[inst] = (rv[start:stop] + physical["input"][f"mu_{inst}"]
                + physical["rv_slope"]*self.trend_time(data.t) + physical["rv_quad"]*self.trend_time(data.t)**2)
            start = stop
        start = 0
        for inst, data in self.dataset.astrometry.items():
            stop = start+len(data.t)
            out_ast[inst] = ast[start:stop] + astrometric_baseline(data.t,data.scan_angle,data.parallax_factor,physical)
            start = stop
        return {"rv": out_rv, "ast": out_ast}

    def trend_time(self, t):
        return np.asarray(t) + (self.dataset.time_ref-self.dataset.rv_trend_epoch)

    def predict_rv(self, physical, instrument, t=None, components=False):
        if instrument not in self.dataset.rv:
            raise KeyError(f"Unknown RV instrument {instrument}")
        t = self.dataset.rv[instrument].t if t is None else _array(t, "relative TCB time")
        parts = {f"p{p}": stellar_rv(t, orbit) for p, orbit in physical["orbits"].items()}
        parts["baseline"] = (np.full(len(t), physical["input"][f"mu_{instrument}"])
                             + physical["rv_slope"]*self.trend_time(t) + physical["rv_quad"]*self.trend_time(t)**2)
        total = sum(parts.values(), np.zeros(len(t)))
        return (total, parts) if components else total

    def predict_al(self, physical, instrument, t=None, scan_angle=None,
                   parallax_factor=None, components=False):
        data = self.dataset.astrometry[instrument]
        if t is None:
            if scan_angle is not None or parallax_factor is not None:
                raise ValueError("To override AL geometry, also provide t.")
            t, scan_angle, parallax_factor = data.t, data.scan_angle, data.parallax_factor
        else:
            t = _array(t, "relative TCB time")
            if scan_angle is None or parallax_factor is None:
                raise ValueError("New AL times require scan_angle (rad) and parallax_factor.")
            scan_angle, parallax_factor = _array(scan_angle, "scan_angle"), _array(parallax_factor, "parallax_factor")
            if not len(t) == len(scan_angle) == len(parallax_factor):
                raise ValueError("New AL geometry arrays must have matching lengths.")
        parts = {}
        for p, orbit in physical["orbits"].items():
            if p in self.dataset.astrometric_planets:
                x, y = stellar_sky_motion(t, orbit)
                parts[f"p{p}"] = project_al(x, y, scan_angle)
            else:
                parts[f"p{p}"] = np.zeros(len(t))
        parts["baseline"] = astrometric_baseline(t, scan_angle, parallax_factor, physical)
        total = sum(parts.values(), np.zeros(len(t)))
        return (total, parts) if components else total

    def predict_sky(self, physical, t, planet=None):
        """Modeled east,north in mas; excluded planet components are zero.

        Use stellar_sky_motion(t, physical_orbit) for a hypothetical contribution
        independent of the dataset's selection. No invented 2D measurements.
        """
        t = _array(t, "relative TCB time")
        x, y = np.zeros(len(t)), np.zeros(len(t))
        selected = physical["orbits"] if planet is None else {int(planet): physical["orbits"][int(planet)]}
        for p, orbit in selected.items():
            if p not in self.dataset.astrometric_planets:
                continue
            if not np.isfinite(orbit["alpha_phot"]):
                raise ValueError("Sky prediction requires parallax.")
            dx, dy = stellar_sky_motion(t, orbit)
            x += dx
            y += dy
        return x, y


class Likelihood:
    """Independent Gaussian data with per-instrument additive white jitter.

    A future covariance/noise model can replace this component without
    changing the orbit predictor or the sampler.
    """
    def __init__(self, dataset):
        self.dataset = dataset

    def loglike(self, theta):
        try:
            p = self.dataset.parameter_space.to_physical(theta, derived=False)
            value = 0.
            predictions = self.dataset.model.observed(p)
            for kind, observations in (("rv", self.dataset.rv), ("ast", self.dataset.astrometry)):
                for inst, data in observations.items():
                    jitter = p["input"][f"sigma_w_{inst}"]
                    if jitter < 0:
                        return -np.inf
                    model = predictions[kind][inst]
                    var = data.yerr**2 + jitter**2
                    value += -.5*np.sum((data.y-model)**2/var + np.log(2*np.pi*var))
            return float(value) if np.isfinite(value) else -np.inf
        except (ValueError, FloatingPointError, OverflowError):
            return -np.inf

    def residuals(self, theta):
        p = self.dataset.parameter_space.to_physical(theta)
        out = {}
        for kind, observations in (("rv", self.dataset.rv), ("astrometry", self.dataset.astrometry)):
            out[kind] = {}
            for inst, data in observations.items():
                model = (self.dataset.model.predict_rv(p, inst) if kind == "rv"
                         else self.dataset.model.predict_al(p, inst))
                sigma = np.sqrt(data.yerr**2 + p["input"][f"sigma_w_{inst}"]**2)
                out[kind][inst] = dict(t=data.t, residual=data.y-model,
                                       sigma=sigma, normalized=(data.y-model)/sigma, model=model)
        return out


class MarginalizationError(RuntimeError):
    """A numerical integral/draw failed; never silently replace it with a profile fit."""


def _log_normal_interval_scalar(a, b):
    """Scalar counterpart of _log_normal_interval for RV offset integrals."""
    if a > 0:
        a, b = -b, -a
    x, y = special.log_ndtr(a), special.log_ndtr(b)
    return float(y + np.log(-np.expm1(x-y)))


def _log_normal_interval(a, b):
    """log(Phi(b)-Phi(a)), including far tails, using symmetry and expm1."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    flip = a > 0
    lo, hi = np.where(flip, -b, a), np.where(flip, -a, b)
    x, y = special.log_ndtr(lo), special.log_ndtr(hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        return y + np.log(-np.expm1(x-y))


def _truncated_normal_quantile(a, b, u):
    """Standard-normal truncated inverse CDF without subtracting near-unit CDFs."""
    a, b, u = np.broadcast_arrays(a, b, u)
    flip = a > 0
    lo, hi = np.where(flip, -b, a), np.where(flip, -a, b)
    v = np.where(flip, 1-u, u)
    lp = np.logaddexp(special.log_ndtr(lo),
                      np.log(np.clip(v, 1e-15, 1-1e-15)) + _log_normal_interval(lo, hi))
    z = special.ndtri_exp(lp)
    return np.where(flip, -z, z)


def _box_setup(mean, cov, lower, upper):
    """Put the most restrictive marginal first in the Genz conditioning integral."""
    sig = np.sqrt(np.diag(cov))
    order = np.argsort(_log_normal_interval((lower-mean)/sig, (upper-mean)/sig))
    return (order, np.linalg.cholesky(cov[np.ix_(order, order)]),
            (lower-mean)[order], (upper-mean)[order])


def _box_paths(u, chol, lower, upper):
    """Separation-of-variables transform: latent Gaussian paths and log weights."""
    n, k = len(u), len(lower)
    z, logw = np.zeros((n, k)), np.zeros(n)
    for j in range(k):
        shift = z[:, :j] @ chol[j, :j]
        a, b = (lower[j]-shift)/chol[j, j], (upper[j]-shift)/chol[j, j]
        logw += _log_normal_interval(a, b)
        if j < u.shape[1]:
            z[:, j] = _truncated_normal_quantile(a, b, u[:, j])
    return z, logw


def _box_boundary_proposal(mean, cov, lower, upper):
    """Exact active-set mode and exponential proposal for extreme Gaussian tails.

    Enumerating at most 3**4 active sets avoids optimizer tolerance failures.
    Coordinates not at a boundary are integrated conditionally, preserving
    every finite bound. Exponential changes of variables cancel the large
    linear term at the constrained mode; no Gaussian tail is discarded.
    """
    from itertools import product
    k=len(mean); Q=np.linalg.inv(cov); best=None; cost=np.inf
    for status in product((-1,0,1), repeat=k):
        fixed=np.flatnonzero(status); free=np.flatnonzero(np.array(status)==0)
        x=mean.copy()
        for j in fixed: x[j]=lower[j] if status[j]<0 else upper[j]
        if not np.all(np.isfinite(x)): continue
        if len(free) and len(fixed):
            x[free]=mean[free]-np.linalg.solve(Q[np.ix_(free,free)],Q[np.ix_(free,fixed)]@(x[fixed]-mean[fixed]))
        if np.any(x<lower) or np.any(x>upper): continue
        delta=x-mean; c=delta@Q@delta
        if c<cost: cost,best=c,(x,fixed,free)
    if best is None or not len(best[1]):
        raise MarginalizationError("Cannot locate the constrained Gaussian mode.")
    mode,A,B=best
    ca=cov[np.ix_(A,A)]; qa=np.linalg.inv(ca)
    direction=np.where(mode[A]==lower[A],1.,-1.)
    width=upper[A]-lower[A]
    rate=direction*(qa@(mode[A]-mean[A]))
    if np.any(rate < -1e-6): raise MarginalizationError("Inconsistent constrained Gaussian active set.")
    rate=np.maximum(rate,0.)
    # For vanishing gradients the proposal is uniform over the original bound.
    normalizer=np.where(rate>0,-np.expm1(-rate*width),1.)
    if np.any((rate==0)&~np.isfinite(width)):
        raise MarginalizationError("Unbounded zero-rate proposal.")
    logq0=np.where(rate>0,np.log(np.maximum(rate,1e-300))-np.log(normalizer),-np.log(width))
    logscale=stats.multivariate_normal.logpdf(mode[A],mean=mean[A],cov=ca)-logq0.sum()
    if len(B):
        transfer=cov[np.ix_(B,A)]@qa
        cb=cov[np.ix_(B,B)]-transfer@cov[np.ix_(A,B)]
    else: transfer,cb=None,None
    def propose(u, smooth=False):
        delta=np.empty_like(u)
        for j in range(len(A)):
            if smooth:
                # Flatten the logarithmic endpoint of the exponential inverse
                # CDF for cubature. Work in log space to avoid rounding u to 1.
                lc=4*np.log1p(-u[:,j])
                mapped=-np.expm1(lc)
                delta[:,j]=(-np.logaddexp(lc,-rate[j]*width[j]+np.log(mapped))/rate[j]
                            if rate[j]>0 else mapped*width[j])
            else:
                delta[:,j]=(-np.log1p(-u[:,j]*normalizer[j])/rate[j] if rate[j]>0 else u[:,j]*width[j])
        delta*=direction
        x=mode[A]+delta
        logw=-0.5*np.einsum('ni,ij,nj->n',delta,qa,delta)
        if smooth:
            logw+=np.sum(np.log(4.)+3*np.log1p(-u),axis=1)
        return x,logw
    def conditional(x):
        return mean[B]+transfer@(x-mean[A]),cb
    return A,B,propose,conditional,float(logscale)


def _log_gaussian_box_extreme(mean,cov,lower,upper,rtol):
    from scipy.integrate import cubature
    if len(mean) == 2:
        # Integrate the second coordinate analytically. Its maximum conditional
        # interval mass supplies a stable scale even when both tails underflow.
        order, chol, lo, hi = _box_setup(mean, cov, lower, upper)
        first = float(_log_normal_interval(lo[0]/chol[0,0], hi[0]/chol[0,0]))
        endpoints = chol[1,0]*np.array([lo[0],hi[0]])/chol[0,0]
        target = np.clip((lo[1]+hi[1])/2, np.min(endpoints), np.max(endpoints))
        scale = first + float(_log_normal_interval(
            (lo[1]-target)/chol[1,1], (hi[1]-target)/chol[1,1]))
        def conditional_integrand(u):
            return np.exp(_box_paths(u,chol,lo,hi)[1]-scale)
        result=cubature(conditional_integrand,np.zeros(1),np.ones(1),
            rule='gk21',rtol=rtol,atol=0.,max_subdivisions=2000)
        if result.status!='converged' or result.estimate<=0:
            raise MarginalizationError("Bivariate tail integral failed to converge.")
        return float(scale+np.log(result.estimate))
    A,B,propose,conditional,scale=_box_boundary_proposal(mean,cov,lower,upper)
    def integrand(u):
        x,lw=propose(u,smooth=True)
        if len(B):
            means=np.array([conditional(row)[0] for row in x])
            cv=conditional(x[0])[1]; sig=np.sqrt(np.diag(cv))
            outside=np.sum(special.ndtr((lower[B]-means)/sig)+special.ndtr((means-upper[B])/sig),axis=1)
            for j in np.flatnonzero(outside>1e-12):
                lw[j]+=_log_gaussian_box(means[j],cv,lower[B],upper[B],rtol)
        return np.exp(lw)
    # The smoothed exponential transform contributes a product of cubic
    # Jacobians. With 3--4 active bounds even the nearly constant tail weight
    # therefore becomes a polynomial of total degree 9--12. The degree-7
    # Genz--Malik rule can exhaust its subdivisions on this benign integrand.
    # A tensor Gauss--Kronrod rule integrates that product accurately; gk15
    # bounds the cost at 15**4 nodes per region (only up to four linear terms).
    result=cubature(integrand,np.zeros(len(A)),np.ones(len(A)),
        rule='gk21' if len(A)<=2 else 'gk15',rtol=rtol,atol=0.,max_subdivisions=2000)
    if result.status!='converged' or result.estimate<=0:
        raise MarginalizationError("Extreme finite-prior Gaussian integral failed to converge.")
    return float(scale+np.log(result.estimate))


def _draw_gaussian_box_extreme(mean,cov,lower,upper,rng):
    A,B,propose,conditional,_=_box_boundary_proposal(mean,cov,lower,upper)
    for _ in range(4000):
        x,lw=propose(rng.random((64,len(A))))
        for index in np.flatnonzero(np.log(rng.random(64))<=lw):
            if len(B):
                mu,cv=conditional(x[index])
                lp=_log_gaussian_box(mu,cv,lower[B],upper[B])
                if np.log(rng.random())>lp: continue
                rest=_draw_gaussian_box(mu,cv,lower[B],upper[B],rng)
            result=np.empty(len(mean)); result[A]=x[index]
            if len(B): result[B]=rest
            return result
    raise MarginalizationError("Extreme conditional Gaussian rejection draw did not converge.")


def _log_gaussian_box(mean, cov, lower, upper, rtol=1e-8):
    """Deterministic Gaussian rectangle probability (at most four dimensions).

    Interior and inactive-bound shortcuts use union-bound error budgets.
    Boundary cases use adaptive deterministic cubature; failed convergence
    raises, not -inf.
    """
    from scipy.integrate import cubature
    bounded = np.isfinite(lower) | np.isfinite(upper)
    if not np.any(bounded):
        return 0.0
    if not np.all(bounded):
        return _log_gaussian_box(mean[bounded],cov[np.ix_(bounded,bounded)],
                                 lower[bounded],upper[bounded],rtol)
    sig = np.sqrt(np.diag(cov))
    a, b = (lower-mean)/sig, (upper-mean)/sig
    if len(mean) == 1:
        return float(_log_normal_interval(a[0], b[0]))
    if np.count_nonzero(cov-np.diag(np.diag(cov))) == 0:
        return float(np.sum(_log_normal_interval(a, b)))
    outside_bound = np.sum(special.ndtr(a) + special.ndtr(-b))
    if outside_bound <= min(1e-12, rtol/4):
        return 0.0
    # Remove numerically inactive constraints only after certifying the error
    # relative to the retained rectangle probability. The union bound applies
    # regardless of correlations: 0 <= P(retained)-P(full) <= sum P(omitted tail).
    # A small *marginal* tail alone is insufficient when the retained event is
    # rare. Keep this calculation in log space, including tails below underflow.
    log_outside = np.logaddexp(special.log_ndtr(a), special.log_ndtr(-b))
    inactive = log_outside < np.log(min(1e-12, rtol/8))
    if np.any(inactive) and not np.all(inactive):
        keep = ~inactive
        try:
            retained = _log_gaussian_box(mean[keep], cov[np.ix_(keep, keep)],
                lower[keep], upper[keep], rtol/2)
        except MarginalizationError:
            pass  # The full integral below still has its original tolerance.
        else:
            log_omitted = special.logsumexp(log_outside[inactive])
            if log_omitted <= retained + np.log(rtol/4):
                # Half of the requested budget is reserved for quadrature;
                # at most a quarter is used by this dimension reduction.
                return retained
    if np.any(a > 8) or np.any(b < -8):
        return _log_gaussian_box_extreme(mean,cov,lower,upper,rtol)
    order, chol, lo, hi = _box_setup(mean, cov, lower, upper)
    # Every later conditional mass is <= 1. Scaling by the first mass
    # also keeps extreme univariate tails representable.
    scale = float(_log_normal_interval(lo[0]/chol[0, 0], hi[0]/chol[0, 0]))
    def integrand(u):
        return np.exp(_box_paths(u, chol, lo, hi)[1]-scale)
    result = cubature(integrand, np.zeros(len(mean)-1), np.ones(len(mean)-1),
                      rule="genz-malik" if len(mean) > 2 else "gk21",
                      rtol=rtol, atol=0.0, max_subdivisions=2000)
    if result.status != "converged" or result.estimate <= 0 or not np.isfinite(result.estimate):
        raise MarginalizationError(
            "Finite-prior Gaussian box integral did not converge. "
            "Use marginalize_linear=False (or select only RV offsets); priors were not widened.")
    return float(scale + np.log(result.estimate))


def _draw_gaussian_box(mean, cov, lower, upper, rng):
    """Independent rejection draw from the rectangular truncated Gaussian.

    Genz sequential proposals handle small univariate tail probabilities;
    accept/reject includes every conditional interval mass (no Gibbs burn-in).
    """
    if len(mean) == 1:
        sigma = np.sqrt(cov[0, 0])
        return mean + sigma*_truncated_normal_quantile(
            (lower-mean)/sigma, (upper-mean)/sigma, rng.random(1))
    sig = np.sqrt(np.diag(cov))
    if np.count_nonzero(cov-np.diag(np.diag(cov))) == 0:
        return mean + sig*_truncated_normal_quantile(
            (lower-mean)/sig, (upper-mean)/sig, rng.random(len(mean)))
    if np.sum(special.ndtr((lower-mean)/sig)+special.ndtr((mean-upper)/sig)) < 0.1:
        chol = np.linalg.cholesky(cov)
        for _ in range(1000):
            value = mean + chol @ rng.standard_normal(len(mean))
            if np.all((value >= lower) & (value <= upper)):
                return value
    if np.any((lower-mean)/sig > 8) or np.any((upper-mean)/sig < -8):
        return _draw_gaussian_box_extreme(mean,cov,lower,upper,rng)
    order, chol, lo, hi = _box_setup(mean, cov, lower, upper)
    ceiling = float(_log_normal_interval(lo[0]/chol[0, 0], hi[0]/chol[0, 0]))
    for _ in range(4000):
        z, logw = _box_paths(rng.random((256, len(mean))), chol, lo, hi)
        keep = np.flatnonzero(np.log(rng.random(256)) <= logw-ceiling)
        if len(keep):
            value = np.empty(len(mean))
            value[order] = mean[order] + chol @ z[keep[0]]
            return value
    raise MarginalizationError("Conditional truncated-Gaussian draw failed; no approximate draw was substituted.")


class _LinearGaussianBlock:
    """Normalized integral of Gaussian data times proper independent linear priors."""
    def __init__(self, names, design, priors):
        self.names, self.X = list(names), np.asarray(design, float)
        self._loglike_floor = None
        self._own_logl_peak = np.inf
        self._last_pruning = None
        self.center, self.precision, self.lower, self.upper = [], [], [], []
        self.log_prior_constant = 0.0
        for name in names:
            p, h = priors[name], priors[name].hyperparameters
            if p.distribution == "uniform":
                center, precision = (h[0]+h[1])/2, 0.0
                self.log_prior_constant -= np.log(h[1]-h[0])
            elif p.distribution in {"normal", "truncatednormal"}:
                center, precision = h[0], 1/h[1]**2
                self.log_prior_constant -= np.log(h[1]) + 0.5*np.log(2*np.pi)
                if p.distribution == "truncatednormal":
                    self.log_prior_constant -= float(_log_normal_interval(
                        (h[2]-h[0])/h[1], (h[3]-h[0])/h[1]))
            else:
                raise ValueError(f"Unsupported marginal prior for {name}: {p.distribution}")
            self.center.append(center)
            self.precision.append(precision)
            lo, hi = p.support
            self.lower.append(lo-center)
            self.upper.append(hi-center)
        self.center, self.precision, self.lower, self.upper = map(
            np.asarray, (self.center, self.precision, self.lower, self.upper))
        self._precision_matrix = np.diag(self.precision)
        self._identity = np.eye(len(names))
        self._scalar = len(names) == 1
        if self._scalar:
            self._x = self.X[:, 0]
            self._x2 = self._x**2
        # An improper Gaussian integral cannot be used for a rank-deficient
        # flat-prior block, even though the original bounded model is proper.
        rank_design = np.vstack([self.X, np.diag(np.sqrt(self.precision))])
        if np.linalg.matrix_rank(rank_design) < len(names):
            raise ValueError("Rank-deficient linear block; sample these parameters explicitly.")

    def conditional(self, residual, variance, rtol=1e-8):
        # residual is evaluated at prior centers, avoiding cancellation of
        # enormous absolute RV zeros / proper motions in r'Wr-b'Q^-1 b.
        w = 1/variance
        if self._scalar:
            # Exact scalar Gaussian completion, including the original prior
            # density and finite-interval mass; no matrix decompositions.
            precision = np.dot(w, self._x2) + self.precision[0]
            mean = np.dot(self._x*w, residual)/precision
            cov = 1/precision
            remainder = residual-self._x*mean
            lo, hi = (self.lower[0]-mean)*np.sqrt(precision), (self.upper[0]-mean)*np.sqrt(precision)
            mass = _log_normal_interval_scalar(lo, hi)
            logl = (-0.5*(np.sum(remainder**2*w + np.log(2*np.pi*variance))
                          + self.precision[0]*mean**2)
                    + self.log_prior_constant + 0.5*np.log(2*np.pi/precision) + mass)
            return float(logl), np.array([mean]), np.array([[cov]])
        precision = self.X.T @ (w[:, None]*self.X) + self._precision_matrix
        # RV t^2 columns and astrometric mas/yr^2 columns have different scales.
        # Scale the solve, retaining the Jacobian in the log determinant.
        scale = np.sqrt(np.diag(precision))
        normalized = precision / scale[:, None] / scale[None, :]
        chol = np.linalg.cholesky(normalized)
        mean = np.linalg.solve(normalized, (self.X.T @ (w*residual))/scale)/scale
        cov = np.linalg.solve(normalized, self._identity)/scale[:, None]/scale[None, :]
        remainder = residual-self.X @ mean
        logl = (-0.5*(np.sum(remainder**2*w + np.log(2*np.pi*variance))
                       + np.sum(self.precision*mean**2))
                + self.log_prior_constant + len(mean)/2*np.log(2*np.pi)
                - np.log(np.diag(chol)).sum() - np.log(scale).sum())
        self._last_pruning = None
        if self._loglike_floor is not None:
            bounded = np.isfinite(self.lower) | np.isfinite(self.upper)
            if np.any(bounded):
                sigma = np.sqrt(np.diag(cov))[bounded]
                lp = _log_normal_interval((self.lower[bounded]-mean[bounded])/sigma,
                                          (self.upper[bounded]-mean[bounded])/sigma)
                upper = min(float(logl+np.min(lp)), self._own_logl_peak)
                if upper < self._loglike_floor:
                    self._last_pruning = dict(returned_block_loglike=upper, block_floor=self._loglike_floor)
                    return upper, mean, cov
        logl += _log_gaussian_box(mean, cov, self.lower, self.upper, rtol)
        return float(logl), mean, cov


class MarginalizedLikelihood:
    """Optional collapse of RV offsets and the four astrometric baseline terms.

    The Dataset retains its full parameter space and full likelihood. This
    adapter has a reduced parameter_space for the sampler only. Unsupported
    priors remain explicit with True; an explicit name list validates strictly.
    True integrates eligible RV offsets/trends and astrometric baseline terms,
    including parallax for positive-support, dark-companion K models. Unsupported
    parameterizations/priors remain explicit; no prior is changed. "legacy"
    retains the 0.3 default (explicit parallax and RV trends). False samples all
    coordinates; a name list requests a strict selection. Jitters remain sampled.
    """
    def __init__(self, dataset, marginalize_linear=True, *, rtol=1e-8):
        self.dataset, self.rtol = dataset, float(rtol)
        if not 0 < self.rtol <= 1e-5:
            raise ValueError("linear_rtol must be in (0, 1e-5].")
        full = dataset.parameter_space
        candidates = [f"mu_{i}" for i in dataset.rv]
        candidates += [k for k in ("rv_slope", "rv_quad") if k in full.priors]
        if dataset.astrometry:
            candidates += ["ra_off", "pmra", "dec_off", "pmdec", "parallax"]
            candidates += [k for k in ("accra", "accdec") if k in full.priors]
        eligible = [k for k in candidates if not full.priors[k].fixed and
                    full.priors[k].distribution in {"uniform", "normal", "truncatednormal"}]
        parallax_supported = self.supports_parallax(dataset)
        if marginalize_linear is True:
            names = [k for k in eligible if k != 'parallax' or parallax_supported]
        elif isinstance(marginalize_linear, str) and marginalize_linear == 'legacy':
            names = [k for k in eligible if k not in {'rv_slope', 'rv_quad', 'parallax'}]
        elif marginalize_linear is False:
            names = []
        elif isinstance(marginalize_linear, (list, tuple)):
            names = list(marginalize_linear)
            if len(set(names)) != len(names) or set(names)-set(eligible):
                raise ValueError("Explicit marginalization names must be unique, free linear parameters with supported priors.")
        else:
            raise TypeError("marginalize_linear must be bool, 'legacy', or a list of parameter names.")
        self.names, self.rv_blocks, self.ast_block = names, {}, None
        self.rv_block = None
        rv_names = [k for k in candidates if k in names and (k.startswith("mu_") or k in {"rv_slope", "rv_quad"})]
        if any(k in names for k in ("rv_slope", "rv_quad")):
            design = []
            for inst, data in dataset.rv.items():
                tau = dataset.model.trend_time(data.t)
                cols = {f"mu_{i}": np.full(len(tau), float(i == inst)) for i in dataset.rv}
                cols.update(rv_slope=tau, rv_quad=tau**2)
                design.append(np.column_stack([cols[k] for k in rv_names]))
            self.rv_block = _LinearGaussianBlock(rv_names, np.vstack(design), full.priors)
        for inst, data in ({} if self.rv_block else dataset.rv).items():
            key = f"mu_{inst}"
            if key in names:
                self.rv_blocks[inst] = _LinearGaussianBlock([key], np.ones((len(data.t), 1)), full.priors)
        self._collapse_parallax = "parallax" in names
        if self._collapse_parallax and not parallax_supported:
            raise ValueError("Parallax marginalization requires positive prior support, dark "
                             "astrometric companions parameterized by K, and no alpha_star "
                             "amplitudes in the RV model. Keep parallax explicitly sampled "
                             "for other parameterizations; priors were not changed.")
        ast_names = [k for k in ["ra_off", "pmra", "dec_off", "pmdec", "accra", "accdec", "parallax"] if k in names]
        if ast_names:
            design = []
            for data in dataset.astrometry.values():
                sn, cs, t = np.sin(data.scan_angle), np.cos(data.scan_angle), data.t/YEAR
                cols = dict(ra_off=sn, pmra=t*sn, dec_off=cs, pmdec=t*cs,
                            accra=0.5*t**2*sn, accdec=0.5*t**2*cs, parallax=data.parallax_factor)
                design.append(np.column_stack([cols[k] for k in ast_names]))
            self.ast_block = _LinearGaussianBlock(ast_names, np.vstack(design), full.priors)
        reduced = full.to_dict()
        for block in [*self.rv_blocks.values(), *([self.rv_block] if self.rv_block else []), *([self.ast_block] if self.ast_block else [])]:
            for key, center in zip(block.names, block.center):
                reduced[key] = dict(distribution="fixed", hyperparameters=float(center))
        self.parameter_space = ParameterSpace(reduced, dataset.rv, dataset.astrometry,
            full.ephemeris_correlations, astrometric_planets=dataset.astrometric_planets)

    @staticmethod
    def supports_parallax(dataset):
        """Conservative domain validated against explicit-prior quadrature.

        In particular, an angular-amplitude RV planet would make the RV model
        depend inversely on parallax, even if excluded from the Gaia signal.
        """
        ps = dataset.parameter_space
        prior = ps.priors.get('parallax')
        return bool(dataset.astrometry and prior is not None and prior.support[0] > 0
            and all(b['amplitude'] != 'alpha_star' for b in ps.blocks.values())
            and all(f'K_p{p}' in ps.priors and ps.priors[f'flux_ratio_p{p}'].fixed
                    and ps.priors[f'flux_ratio_p{p}'].hyperparameters == 0.
                    for p in dataset.astrometric_planets))

    def _evaluate(self, theta, rng=None, predictions=None, groups=("rv", "ast")):
        # Conditional draws always use the exact finite-prior integral, even
        # after this adapter has served a bounded mixture evaluation.
        if rng is not None:
            for block in (self.rv_block, self.ast_block):
                if block is not None:
                    block._loglike_floor = None
        ps, ds = self.parameter_space, self.dataset
        if predictions is None:
            physical = ps.to_physical(theta, derived=False)
            predictions = ds.model.observed(physical)
            values = dict(physical["input"])
        else:
            values = ps.unpack(theta)
        if self._collapse_parallax and 'ast' in groups:
            # Include annual parallax AND the orbital reflex, evaluated in K.
            column = []
            for inst, data in ds.astrometry.items():
                tau = data.t/YEAR
                east = values["ra_off"] + values["pmra"]*tau + .5*values.get("accra",0.)*tau**2
                north = values["dec_off"] + values["pmdec"]*tau + .5*values.get("accdec",0.)*tau**2
                baseline = east*np.sin(data.scan_angle) + north*np.cos(data.scan_angle)
                column.append((predictions["ast"][inst]-baseline)/values["parallax"])
            self.ast_block.X[:, -1] = np.concatenate(column)
            if self.ast_block._scalar:
                # With fixed sky baseline, parallax is the sole linear term.
                # Its design changes with the nonlinear orbit at every call.
                # Pickling does not preserve NumPy views into another array.
                self.ast_block._x = self.ast_block.X[:, 0]
                self.ast_block._x2 = self.ast_block._x**2
        logl = 0.0
        rv_residuals, rv_variances = [], []
        for inst, data in (ds.rv if 'rv' in groups else {}).items():
            residual = data.y-predictions["rv"][inst]
            if values[f"sigma_w_{inst}"] < 0:
                raise ValueError("Jitter must be nonnegative.")
            variance = data.yerr**2 + values[f"sigma_w_{inst}"]**2
            if self.rv_block is not None:
                rv_residuals.append(residual)
                rv_variances.append(variance)
                continue
            block = self.rv_blocks.get(inst)
            if block is None:
                logl -= 0.5*np.sum(residual**2/variance + np.log(2*np.pi*variance))
            else:
                part, mean, cov = block.conditional(residual, variance, self.rtol)
                logl += part
                if rng is not None:
                    draw = block.center + _draw_gaussian_box(mean, cov, block.lower, block.upper, rng)
                    values.update(zip(block.names, draw))
        if self.rv_block is not None and rv_residuals:
            block = self.rv_block
            part, mean, cov = block.conditional(np.concatenate(rv_residuals), np.concatenate(rv_variances), self.rtol)
            logl += part
            if rng is not None:
                values.update(zip(block.names, block.center + _draw_gaussian_box(mean, cov, block.lower, block.upper, rng)))
        residuals, variances = [], []
        for inst, data in (ds.astrometry if 'ast' in groups else {}).items():
            if values[f"sigma_w_{inst}"] < 0:
                raise ValueError("Jitter must be nonnegative.")
            residuals.append(data.y-predictions["ast"][inst])
            variances.append(data.yerr**2+values[f"sigma_w_{inst}"]**2)
        if residuals:
            residual, variance = np.concatenate(residuals), np.concatenate(variances)
            block = self.ast_block
            if block is None:
                logl -= 0.5*np.sum(residual**2/variance + np.log(2*np.pi*variance))
            else:
                part, mean, cov = block.conditional(residual, variance, self.rtol)
                logl += part
                if rng is not None:
                    draw = block.center + _draw_gaussian_box(mean, cov, block.lower, block.upper, rng)
                    values.update(zip(block.names, draw))
        return float(logl), values

    def loglike(self, theta):
        try:
            return self._evaluate(theta)[0]
        except (ValueError, FloatingPointError, OverflowError):
            return -np.inf

    def expand(self, reduced_samples, seed=42):
        """Independent conditional draws, including independent draws for repeats."""
        rng = np.random.default_rng(seed)
        keys = self.dataset.parameter_space.free_names
        return np.asarray([[values[k] for k in keys] for values in
                           (self._evaluate(theta, rng)[1] for theta in reduced_samples)])


# ---------- Parallel Dynamic Nested Sampling ----------
from contextlib import contextmanager


def _nthreads(n):
    if isinstance(n, bool) or int(n) != n or n < 1:
        raise ValueError("nthreads must be a positive integer (worker processes).")
    return int(n)


@contextmanager
def _parallel_environment():
    """Avoid BLAS oversubscription in both current and spawned processes."""
    from threadpoolctl import threadpool_limits
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ[k] = "1"
        with threadpool_limits(limits=1):
            yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class DynestyRunner:
    def __init__(self, dataset):
        self.dataset = dataset

    def run(self, *, nthreads=1, nlive=500, nlive_batch=250, dlogz_init=0.01,
            n_effective=5000, sample="rwalk", bound="multi", walks=25,
            seed=42, progress=True, resume=False, checkpoint_every=60.,
            maxcall=None, maxiter=None, maxbatch=None, sampler_kwargs=None,
            run_kwargs=None, marginalize_linear=True, linear_rtol=1e-8):
        """Run dynamic nested sampling with optional cached multiprocessing.

        nthreads counts worker PROCESSES. Use nthreads=1 for serial operation.
        Progress uses dynesty's native text display without notebook widgets;
        there is no meaningful fixed completion percentage. Checkpoints are
        dynesty-version-specific trusted pickle files, distinct from portable
        final results. maxcall/maxiter/maxbatch can stop before convergence.
        """
        import dynesty
        from dynesty.pool import Pool
        nthreads = _nthreads(nthreads)
        ds = self.dataset
        comparison = isinstance(ds, ModelComparison)
        if comparison and marginalize_linear is not True:
            raise ValueError("Model comparison requires marginalize_linear=True.")
        adapter = ds.make_likelihood(rtol=linear_rtol) if comparison else MarginalizedLikelihood(ds, marginalize_linear, rtol=linear_rtol)
        ps = adapter.parameter_space
        loglike = adapter.loglike_blob if comparison else (adapter.loglike if adapter.names else ds.likelihood.loglike)
        ds.validate()
        if ps.ndim == 0:
            raise ValueError("No nonlinear coordinates remain. Evaluate MarginalizedLikelihood.loglike([]) directly for logZ.")
        if int(nlive) != nlive or nlive < 2*ps.ndim + 1:
            raise ValueError(f"Use at least {2*ps.ndim+1} live points for this problem.")
        if not ds.out_folder:
            raise ValueError("Set out_folder when loading the dataset.")
        if checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be positive.")
        if int(nlive_batch) != nlive_batch or nlive_batch < 2*ps.ndim + 1:
            raise ValueError("nlive_batch must be an integer at least 2*ndim+1.")
        if n_effective <= 0 or dlogz_init <= 0:
            raise ValueError("n_effective and dlogz_init must be positive.")
        for label, cap in (("maxcall", maxcall), ("maxiter", maxiter), ("maxbatch", maxbatch)):
            if cap is not None and (int(cap) != cap or cap < (0 if label == "maxbatch" else 1)):
                raise ValueError(f"Invalid {label} limit.")
        folder = Path(ds.out_folder)
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "dynesty.checkpoint"
        manifest = folder / "run.json"
        code_hash = _sha256(__file__)
        config = dict(nthreads=nthreads, nlive=nlive, nlive_batch=nlive_batch,
                      dlogz_init=dlogz_init, n_effective=n_effective, sample=sample,
                      bound=bound, walks=walks, seed=seed, maxcall=maxcall,
                      maxiter=maxiter, maxbatch=maxbatch,
                      marginalize_linear=marginalize_linear, linear_rtol=linear_rtol)
        provenance = dict(dataset_sha256=ds.fingerprint(), code_sha256=code_hash,
                          versions=versions(), settings=config, status="running",
                          started_utc=datetime.now(timezone.utc).isoformat(),
                          marginalization={"names": adapter.names,
                              "sampled_names": ps.free_names, "sampled_ndim": ps.ndim,
                              "full_ndim": ds.ndim, "linear_rtol": linear_rtol})
        if resume:
            if not manifest.exists() or not checkpoint.exists():
                raise FileNotFoundError("Resume needs run.json and dynesty.checkpoint.")
            previous = json.loads(manifest.read_text())
            for key in ("dataset_sha256", "code_sha256"):
                if previous[key] != provenance[key]:
                    raise ValueError(f"Cannot resume: {key} differs. Use a new output folder.")
            if previous["versions"]["dynesty"] != dynesty.__version__:
                raise ValueError("Resume requires the same dynesty version.")
            if previous.get("status") == "finished":
                raise ValueError("This run finished. Use load_results(), or start in a new folder.")
            if previous.get("marginalization") != provenance["marginalization"]:
                raise ValueError("Cannot resume: marginalization settings differ. Use a new output folder.")
            provenance["original_settings"] = previous.get("original_settings", previous["settings"])
            provenance["started_utc"] = previous["started_utc"]
        elif manifest.exists() or (folder / "posterior.npz").exists() or checkpoint.exists():
            raise FileExistsError("Output folder already contains a run. Resume explicitly or choose a new folder.")
        skw = dict(bound=bound, sample=sample, walks=walks, nlive=int(nlive),
                   rstate=np.random.default_rng(seed), periodic=ps.periodic or None)
        if comparison:
            skw['blob'] = True  # Save component likelihoods; no second orbital evaluation pass.
        custom_sampler = dict(sampler_kwargs or {})
        reserved = {"loglikelihood", "prior_transform", "ndim", "pool", "queue_size", "use_pool"} | set(skw)
        if reserved & set(custom_sampler):
            raise ValueError(f"Do not override managed sampler options: {reserved & set(custom_sampler)}")
        if set(custom_sampler) - set(inspect.signature(dynesty.DynamicNestedSampler).parameters):
            raise ValueError("Unknown dynesty constructor keyword.")
        skw.update(custom_sampler)
        rkw = dict(nlive_init=int(nlive), nlive_batch=int(nlive_batch),
                   dlogz_init=dlogz_init, n_effective=n_effective,
                   print_progress=bool(progress), checkpoint_file=str(checkpoint),
                   checkpoint_every=checkpoint_every, resume=bool(resume))
        for key, value in (("maxcall", maxcall), ("maxiter", maxiter), ("maxbatch", maxbatch)):
            if value is not None:
                rkw[key] = value
        custom_run = dict(run_kwargs or {})
        if {"checkpoint_file", "resume", "live_points"} & set(custom_run):
            raise ValueError("Checkpoint paths, resume and live-point initialization are managed by ROMEO.")
        if set(custom_run) - set(inspect.signature(dynesty.DynamicNestedSampler.run_nested).parameters):
            raise ValueError("Unknown dynesty run_nested keyword.")
        rkw.update(custom_run)
        # Store every effective user option, including optional nested dynesty settings.
        provenance["settings"]["sampler_kwargs"] = custom_sampler
        provenance["settings"]["run_kwargs"] = custom_run
        _json_text(provenance)  # fail before running if options are not portable
        ds.save(folder)
        _write_json(manifest, provenance)
        engine = None
        try:
            with _parallel_environment():
                if nthreads > 1:
                    with Pool(nthreads, loglike, ps.prior_transform) as pool:
                        if resume:
                            engine = dynesty.DynamicNestedSampler.restore(str(checkpoint), pool=pool)
                        else:
                            engine = dynesty.DynamicNestedSampler(
                                pool.loglike, pool.prior_transform, ps.ndim, pool=pool,
                                queue_size=nthreads,
                                use_pool={"prior_transform": False, "loglikelihood": True,
                                          "propose_point": True, "update_bound": False}, **skw)
                        self._run_engine(engine, rkw, checkpoint)
                        raw = dict(engine.results)
                else:
                    if resume:
                        engine = dynesty.DynamicNestedSampler.restore(str(checkpoint))
                        # A parallel checkpoint uses dynesty's cached wrappers.
                        from dynesty.pool import initializer
                        initializer(loglike, ps.prior_transform, (), {}, (), {})
                    else:
                        engine = dynesty.DynamicNestedSampler(loglike,
                                                               ps.prior_transform, ps.ndim, **skw)
                    self._run_engine(engine, rkw, checkpoint)
                    raw = dict(engine.results)
            provenance["status"] = "finished"
            provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
            provenance["stopping_note"] = (
                "Inspect evidence error, effective sample size and repeated runs. "
                "A call/iteration/batch cap can stop sampling before the requested accuracy.")
            result = (ComparisonResults(ds, raw, provenance=provenance, seed=seed) if comparison
                      else FitResults(ds, raw, provenance=provenance, seed=seed))
            result.save(folder)
            _write_json(manifest, provenance)
            return result
        except BaseException as exc:
            provenance["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            provenance["exception"] = f"{type(exc).__name__}: {exc}"
            _write_json(manifest, provenance)
            raise

    @staticmethod
    def _run_engine(engine, options, checkpoint):
        try:
            engine.run_nested(**options)
        except KeyboardInterrupt:
            # Save while the process pool is still alive.
            engine.save(str(checkpoint))
            raise


# ---------- Portable posterior products and model evaluation ----------
def _mass_ratio_from_function(f_over_mstar):
    """Solve q^3/(1+q)^2 = f/Mstar for nonnegative q (vectorized Newton)."""
    r = np.asarray(f_over_mstar, dtype=float)
    if np.any(r < 0) or not np.all(np.isfinite(r)):
        raise ValueError("Invalid mass function.")
    q = np.cbrt(r) + r
    nonzero = r > 0
    for _ in range(100):
        ratio = q/(1+q)
        value = q*ratio*ratio-r
        derivative = ratio*ratio*(q+3)/(q+1)
        step = np.divide(value, derivative, out=np.zeros_like(q), where=nonzero)
        new = q-step
        new = np.where(new >= 0, new, q/2)
        if np.all(np.abs(new-q) <= 1e-12*np.maximum(q, 1e-12)):
            return new
        q = new
    raise RuntimeError("Mass-ratio conversion did not converge.")


class FitResults:
    """Weighted nested samples, resampled posteriors, derived quantities and views."""
    def __init__(self, dataset, raw, *, provenance=None, seed=42,
                 equal_samples=None, full_samples=None, full_logl=None):
        from dynesty.utils import resample_equal
        self.dataset = dataset
        self.raw = {k: np.asarray(v) for k, v in raw.items()
                    if isinstance(v, (np.ndarray, list, tuple, int, float, np.number))
                    and np.asarray(v).dtype.kind in "biuf"}
        for key in ("samples", "logl", "logwt", "logz", "logzerr"):
            if key not in self.raw:
                raise ValueError(f"Missing nested result field {key}.")
        self.provenance = copy.deepcopy(provenance or {})
        marginalized = self.provenance.get("marginalization", {}).get("names", [])
        nested_samples = np.asarray(self.raw["samples"], dtype=float)
        logw = self.raw["logwt"] - special.logsumexp(self.raw["logwt"])
        self.nested_weights = np.exp(logw)
        if not np.all(np.isfinite(self.nested_weights)) or self.nested_weights.sum() <= 0:
            raise ValueError("Invalid nested weights.")
        if len(self.raw["logl"]) != len(nested_samples) or len(logw) != len(nested_samples):
            raise ValueError("Posterior weights/likelihoods have mismatched lengths.")
        if marginalized:
            adapter = MarginalizedLikelihood(dataset, marginalized,
                rtol=self.provenance["marginalization"].get("linear_rtol", 1e-8))
            if nested_samples.shape[1] != adapter.parameter_space.ndim:
                raise ValueError("Reduced posterior dimension does not match the dataset.")
            if full_samples is None:
                reduced = resample_equal(nested_samples, self.nested_weights,
                                         rstate=np.random.default_rng(seed))
                # Reconstruct only posterior draws, not negligible-weight
                # exploratory nested points far outside the linear prior box.
                self.samples = adapter.expand(reduced, seed=seed+1)
                self.logl = np.array([dataset.likelihood.loglike(t) for t in self.samples])
            else:
                self.samples = np.asarray(full_samples, float)
                self.logl = np.asarray(full_logl, float)
            self.weights = np.full(len(self.samples), 1/len(self.samples))
            self.equal_samples = self.samples.copy() if equal_samples is None else np.asarray(equal_samples, float)
        else:
            self.samples = nested_samples
            self.logl = np.asarray(self.raw["logl"], dtype=float)
            self.weights = self.nested_weights
            self.equal_samples = (resample_equal(self.samples, self.weights,
                rstate=np.random.default_rng(seed)) if equal_samples is None else np.asarray(equal_samples, float))
        if self.samples.ndim != 2 or self.samples.shape[1] != dataset.ndim:
            raise ValueError("Posterior sample dimension does not match the dataset.")
        if self.equal_samples.ndim != 2 or self.equal_samples.shape[1] != dataset.ndim:
            raise ValueError("Equal-weight sample dimension does not match the dataset.")
        if len(self.samples) != len(self.logl):
            raise ValueError("Full samples and full likelihoods have different lengths.")
        self.seed = seed
        self.derived = {}
        self.derived_metadata = {}
        self.information_criteria = {}
        self.posteriors = {
            "posterior_samples": self._expand_samples(self.equal_samples),
            "lnZ": float(self.raw["logz"][-1]),
            "lnZerr": float(self.raw["logzerr"][-1]),
        }
        self.rv = _RVView(self)
        self.astrometry = _AstrometryView(self)

    def _expand_samples(self, samples):
        rows = []
        for theta in samples:
            p = self.dataset.parameter_space.to_physical(theta)
            row = dict(p["input"])
            for number, orbit in p["orbits"].items():
                s = f"_p{number}"
                row.update({k+s: v for k, v in orbit.items()})
                if orbit["ecc"] == 0:
                    # The model uses a conventional omega, but data cannot identify it.
                    row["omega"+s] = np.nan
                    row["Tp"+s] = np.nan
                if abs(np.sin(np.deg2rad(orbit["inc"]))) < 1e-14:
                    row["Omega"+s] = np.nan
            rows.append(row)
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    @property
    def best_fit(self):
        """Independent coordinates of the highest-likelihood sampled point."""
        theta = self.samples[np.argmax(self.logl)]
        return self.dataset.parameter_space.unpack(theta)

    @property
    def effective_sample_size(self):
        return float(1.0/np.sum(self.nested_weights**2))

    def posterior_summary(self, parameters=None):
        """Return a numeric summary of the equal-weight posterior samples.

        By default include all sampled, fixed and currently available derived
        parameters. lower_68/upper_68 are the 16th/84th percentiles of the
        marginal posterior (a central equal-tail 68% credible interval).
        minus/plus are positive distances from the median to those limits.
        std is the posterior population standard deviation (ddof=0), NOT the
        standard error of the mean. n_finite counts the draws used per row.

        Angular coordinates omega, Omega, Mref and phi are unwrapped about
        their circular mean. Their medians are wrapped into [0,360); limits
        are shifted to the same local branch and may extend outside [0,360).
        std is computed on that unwrapped branch. Such a local interval need
        not summarize a broad/multimodal angular posterior well.
        """
        samples = {**self.posteriors["posterior_samples"], **self.derived}
        ps = self.dataset.parameter_space
        if parameters is None:
            parameters = list(dict.fromkeys([*ps.free_names, *ps.fixed_values, *samples]))
        elif isinstance(parameters, str):
            parameters = [parameters]
        else:
            parameters = list(parameters)
        if len(set(parameters)) != len(parameters):
            raise ValueError("Summary parameter names must be unique.")
        columns = ["median", "lower_68", "upper_68", "minus", "plus", "std",
                   "status", "n_finite"]
        rows = []
        for name in parameters:
            if name not in samples:
                raise KeyError(name)
            values = np.asarray(samples[name], dtype=float)
            if values.ndim != 1 or len(values) != len(self.equal_samples):
                raise ValueError(f"Posterior parameter {name} must have one value per equal-weight draw.")
            a = values[np.isfinite(values)]
            row = dict(parameter=name, n_finite=len(a))
            if not len(a):
                row.update({k: np.nan for k in columns[:6]})
                row["status"] = "undefined"
                rows.append(row)
                continue
            circular = name.split("_p")[0] in {"omega", "Omega", "Mref", "phi"}
            if circular:
                centre = np.rad2deg(np.arctan2(np.mean(np.sin(np.deg2rad(a))),
                                               np.mean(np.cos(np.deg2rad(a)))))
                a = centre + (a-centre+180)%360-180
            low, mid, high = np.quantile(a, [.16, .5, .84])
            median = mid % 360 if circular else mid
            if circular and median >= 360:
                # A tiny negative value can round to exactly 360 after modulo.
                median = 0.0
            shift = median-mid
            prior = ps.priors.get(name)
            status = "fixed" if prior is not None and prior.fixed else (
                     "marginalized" if name in self.provenance.get("marginalization", {}).get("names", []) else
                     "sampled" if name in ps.free_names else "derived")
            # Avoid floating-point scatter in an exactly constant array.
            std = 0.0 if np.all(a == a[0]) else float(np.std(a, ddof=0))
            row.update(median=median, lower_68=low+shift, upper_68=high+shift,
                       minus=mid-low, plus=high-mid, std=std, status=status)
            rows.append(row)
        if not rows:
            return pd.DataFrame(columns=columns, index=pd.Index([], name="parameter"))
        return pd.DataFrame(rows).set_index("parameter")[columns]

    def summary(self, parameters=None):
        """Display-oriented summary; defaults to free parameters as before.

        Also includes explicit 16th/84th percentile limits and posterior std.
        Use posterior_summary() for all parameters without printing logZ/ESS.
        """
        names = self.dataset.parameter_space.free_names if parameters is None else parameters
        table = self.posterior_summary(names)
        print(f"logZ = {self.posteriors['lnZ']:.3f} +/- {self.posteriors['lnZerr']:.3f}; "
              f"weighted ESS = {self.effective_sample_size:.0f}")
        return table[["median", "minus", "plus", "std", "lower_68", "upper_68",
                      "status", "n_finite"]]

    def export_posterior_summary(self, path=None, *, parameters=None):
        """Write a tab-separated .dat summary and return its absolute Path.

        Defaults to out_folder/posterior_summary.dat. Exports the current
        in-memory samples, including any newly derived stellar/planet masses,
        without rewriting the binary posterior or running inference.
        Columns: parameter, median, minus, plus, std, status. The file has
        one header row and no additional metadata. Detailed statistics remain
        available through posterior_summary(), and stellar assumptions through
        derived_metadata. Read with pandas.read_csv(path, sep="\\t").
        """
        if path is None:
            if not self.dataset.out_folder:
                raise ValueError("Supply a summary path or set dataset.out_folder.")
            path = Path(self.dataset.out_folder)/"posterior_summary.dat"
        path = Path(path).expanduser().resolve()
        if path.suffix.lower() != ".dat":
            raise ValueError("The posterior summary filename must end in .dat.")
        table = self.posterior_summary(parameters)[
            ["median", "minus", "plus", "std", "status"]]
        content = table.to_csv(
            sep="\t", index=True, index_label="parameter", na_rep="nan", float_format="%.12g")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name+".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
        return path

    def derive_physical_parameters(self, stellar_mass=None, *, stellar_mass_err=None,
                                   seed=123, paired=False):
        """Propagate external Mstar to masses without rerunning inference.

        stellar_mass is a scalar (Msun), a normalized prior dictionary, or
        samples (Msun). With a scalar mean, stellar_mass_err supplies an
        independent Gaussian standard deviation in Msun (zero means fixed).
        This convenience is identical to a normal prior dictionary; negative
        draws are rejected, not clipped. Use a truncated distribution when needed.
        For independent external samples use paired=False.
        paired=True requires one stellar draw for each equal-weight orbital
        draw, in exactly the same order, supplied by the caller.
        One common stellar-mass draw is used for every companion in the system.
        This is NOT a re-fit imposing a new planet-mass prior.
        """
        if stellar_mass_err is not None:
            if "Mstar" in self.dataset.parameter_space.priors:
                raise ValueError("Mstar was part of this model; external stellar_mass_err is not allowed.")
            if (stellar_mass is None or isinstance(stellar_mass, dict)
                    or np.ndim(stellar_mass) != 0 or paired):
                raise ValueError("stellar_mass_err requires a scalar stellar_mass and paired=False.")
            if (np.ndim(stellar_mass_err) != 0 or not np.isfinite(stellar_mass_err)
                    or stellar_mass_err < 0):
                raise ValueError("stellar_mass_err must be a finite nonnegative standard deviation in Msun.")
            if not np.isfinite(stellar_mass) or stellar_mass <= 0:
                raise ValueError("stellar_mass must be a finite positive mean in Msun.")
            if stellar_mass_err > 0:
                stellar_mass = {"distribution": "normal",
                                "hyperparameters": [float(stellar_mass), float(stellar_mass_err)]}
        posterior = self.posteriors["posterior_samples"]
        n = len(self.equal_samples)
        rng = np.random.default_rng(seed)
        if "Mstar" in self.dataset.parameter_space.priors:
            if stellar_mass is not None:
                raise ValueError("Mstar was part of this model; do not overwrite its fitted/fixed values.")
            mass = posterior["Mstar"].copy()
            origin = "Mstar from fitted/fixed model"
        elif stellar_mass is None:
            raise ValueError("Supply an external stellar mass or distribution in solar masses.")
        elif isinstance(stellar_mass, dict):
            if paired:
                raise ValueError("paired=True requires an explicit sample array.")
            prior = Prior.parse(stellar_mass)
            mass = np.full(n, prior.hyperparameters) if prior.fixed else np.asarray(prior.ppf(rng.random(n)))
            origin = {"external_distribution": prior.to_dict(), "independent": True}
        elif np.ndim(stellar_mass) == 0:
            mass = np.full(n, float(stellar_mass))
            origin = "fixed external Mstar"
        else:
            supplied = _array(stellar_mass, "stellar mass samples")
            if paired and len(supplied) != n:
                raise ValueError("Paired stellar samples must match the equal-weight posterior length.")
            mass = supplied.copy() if paired else rng.choice(supplied, n, replace=True)
            origin = {"external_samples_sha256": hashlib.sha256(supplied.tobytes()).hexdigest(),
                      "independent": not paired}
        if np.any(mass <= 0) or not np.all(np.isfinite(mass)):
            raise ValueError("Stellar-mass draws must be positive; use a truncated distribution if needed.")
        derived = {"Mstar": mass}
        for p in self.dataset.parameter_space.planets:
            s = f"_p{p}"
            q = _mass_ratio_from_function(posterior["mass_function"+s]/mass)
            derived["q"+s] = q
            derived["mp"+s] = q*mass*MJUP_PER_MSUN
            derived["msini"+s] = derived["mp"+s]*np.sin(np.deg2rad(posterior["inc"+s]))
            derived["a_rel"+s] = (G*MSUN*mass*(1+q)*
                                  (posterior["P"+s]*DAY/TWO_PI)**2)**(1/3)/AU
        self.derived.update(derived)
        self.posteriors["posterior_samples"].update(derived)
        self.derived_metadata = {
            "stellar_mass_source": origin, "seed": seed,
            "same_stellar_draw_for_all_companions": True,
            "mass_unit": "Mjup", "stellar_mass_unit": "Msun", "a_rel_unit": "AU",
            "assumption": "Independent Keplerian companions. External stellar information must not duplicate correlated orbital constraints.",
        }
        return derived

    def compute_information_criteria(self, *, refine=True, maxiter=10000):
        """AIC/BIC using a constrained maximum-likelihood search, never the median.

        Without successful refinement these are explicitly approximations at
        the best likelihood found. N is the number of scalar observations,
        k the number of independently sampled parameters. The optimization
        domain is the support of the configured priors, without their density.
        """
        ps = self.dataset.parameter_space
        start = self.samples[np.argmax(self.logl)]
        best_theta, best_logl = start, float(np.max(self.logl))
        success, message = False, "Best sampled likelihood only; no ML refinement."
        if refine:
            bounds = [ps.priors[k].support for k in ps.free_names]
            def objective(theta):
                v = ps.unpack(theta)
                for k, value in v.items():
                    lo, hi = ps.priors[k].support
                    if value < lo or value > hi:
                        return np.inf
                for h, k, radius in ps.disk_pairs:
                    if v[h]**2 + v[k]**2 > radius**2:
                        return np.inf
                value = self.dataset.likelihood.loglike(theta)
                return -value if np.isfinite(value) else np.inf
            sol = optimize.minimize(objective, start, bounds=bounds, method="Nelder-Mead",
                                    options={"maxiter": int(maxiter), "xatol": 1e-8, "fatol": 1e-6})
            if np.isfinite(sol.fun) and -sol.fun >= best_logl:
                best_theta, best_logl = sol.x, float(-sol.fun)
            success, message = bool(sol.success), str(sol.message)
        k, n = ps.ndim, self.dataset.ndata
        self.information_criteria = dict(
            AIC=2*k-2*best_logl, BIC=k*np.log(n)-2*best_logl,
            loglike_max_found=best_logl, k=k, n=n, optimizer_converged=success,
            approximate=not success, optimizer_message=message,
            parameters=ps.unpack(best_theta),
            caveat="Compare the same observations and likelihood normalization. This local search does not guarantee the global maximum.")
        return self.information_criteria

    def save(self, folder=None):
        folder = Path(folder or self.dataset.out_folder or "")
        if not folder.is_absolute():
            folder = folder.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / "results.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old["dataset_sha256"] != self.dataset.fingerprint():
                raise FileExistsError("Cannot overwrite results from different data/priors.")
        self.dataset.save(folder)
        arrays = {"raw__"+k: v for k, v in self.raw.items()}
        arrays["equal_samples"] = self.equal_samples
        if self.provenance.get("marginalization", {}).get("names"):
            arrays["full_samples"], arrays["full_logl"] = self.samples, self.logl
        arrays.update({"derived__"+k: v for k, v in self.derived.items()})
        tmp = folder / "posterior.npz.tmp"
        with open(tmp, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(folder / "posterior.npz")
        metadata = {
            "format_version": 1, "romeo_version": __version__, "seed": self.seed,
            "dataset_sha256": self.dataset.fingerprint(), "provenance": self.provenance,
            "derived_metadata": self.derived_metadata, "information_criteria": self.information_criteria,
            "free_names": self.dataset.parameter_space.free_names,
            "posterior_sha256": _sha256(folder / "posterior.npz"),
        }
        _write_json(meta_path, metadata)
        self.export_posterior_summary(folder / "posterior_summary.dat")
        return folder


def load_results(folder):
    """Load portable JSON/NPZ results without running a fit or unpickling code."""
    folder = Path(folder).expanduser().resolve()
    meta = json.loads((folder / "results.json").read_text())
    if meta.get('format_version') == 2 and meta.get('kind') == 'model_comparison':
        return ComparisonResults.load(folder)
    previous_hash = meta.get("provenance", {}).get("code_sha256")
    if previous_hash is not None and previous_hash != _sha256(__file__):
        warnings.warn("These results were produced by a different romeo.py. Model/derived evaluations use the current code.", RuntimeWarning)
    if meta["format_version"] != 1:
        raise ValueError("Unsupported ROMEO result format.")
    if _sha256(folder / "posterior.npz") != meta["posterior_sha256"]:
        raise ValueError("Posterior file integrity check failed.")
    ds = Dataset.from_dict(json.loads((folder / "dataset.json").read_text()), out_folder=folder)
    if ds.fingerprint() != meta["dataset_sha256"]:
        raise ValueError("Saved dataset/priors do not match these results.")
    if ds.parameter_space.free_names != meta["free_names"]:
        raise ValueError("Saved parameter ordering does not match this version.")
    with np.load(folder / "posterior.npz", allow_pickle=False) as data:
        raw = {k[5:]: data[k].copy() for k in data.files if k.startswith("raw__")}
        equal = data["equal_samples"].copy()
        full = data["full_samples"].copy() if "full_samples" in data else None
        full_logl = data["full_logl"].copy() if "full_logl" in data else None
        derived = {k[9:]: data[k].copy() for k in data.files if k.startswith("derived__")}
    for inst, data in ds.astrometry.items():
        audit_path = folder / f"ccd_selection_{inst}.csv"
        if audit_path.exists():
            data.audit = pd.read_csv(audit_path)
    result = FitResults(ds, raw, seed=meta["seed"], provenance=meta["provenance"], equal_samples=equal, full_samples=full, full_logl=full_logl)
    result.derived = derived
    result.posteriors["posterior_samples"].update(derived)
    result.derived_metadata = meta["derived_metadata"]
    result.information_criteria = meta["information_criteria"]
    return result


class _ModelView:
    def __init__(self, result):
        self.result = result

    def _physical_draws(self, n_draws, seed, parameter_values):
        ps = self.result.dataset.parameter_space
        if parameter_values is not None:
            return [ps.to_physical(parameter_values)]
        if int(n_draws) != n_draws or n_draws < 1:
            raise ValueError("n_draws must be a positive integer.")
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(self.result.samples), int(n_draws),
                             replace=True, p=self.result.weights)
        return [ps.to_physical(self.result.samples[j]) for j in indices]


    @staticmethod
    def _summarize(values, return_err):
        low, mid, high = np.quantile(np.asarray(values), [.16, .5, .84], axis=0)
        return (mid, low, high) if return_err else mid


class _RVView(_ModelView):
    def evaluate(self, instrument, t=None, *, parameter_values=None, n_draws=300,
                 seed=0, return_err=False, return_components=False):
        """Predict at relative TCB days. return_err => (median, lower16, upper84).

        Bands describe uncertainty in the latent model, not future noise.
        With return_components return (total, component_dictionary), with
        the same output convention for each component.
        """
        draws = self._physical_draws(n_draws, seed, parameter_values)
        evaluated = [self.result.dataset.model.predict_rv(p, instrument, t, components=True) for p in draws]
        total = self._summarize([a[0] for a in evaluated], return_err)
        if not return_components:
            return total
        return total, {k: self._summarize([a[1][k] for a in evaluated], return_err)
                       for k in evaluated[0][1]}


class _AstrometryView(_ModelView):
    def evaluate(self, instrument, t=None, *, scan_angle=None, parallax_factor=None,
                 parameter_values=None, n_draws=300, seed=0, return_err=False,
                 return_components=False):
        """AL model in mas; new t requires scan angles [rad] and parallax factors."""
        draws = self._physical_draws(n_draws, seed, parameter_values)
        evaluated = [self.result.dataset.model.predict_al(
            p, instrument, t, scan_angle, parallax_factor, components=True) for p in draws]
        total = self._summarize([a[0] for a in evaluated], return_err)
        if not return_components:
            return total
        return total, {k: self._summarize([a[1][k] for a in evaluated], return_err)
                       for k in evaluated[0][1]}

    def sky(self, t, *, planet=None, parameter_values=None, n_draws=300,
            seed=0, return_err=False):
        """Orbit-only east,north in mas; each output can be (median,low,high)."""
        draws = self._physical_draws(n_draws, seed, parameter_values)
        evaluated = [self.result.dataset.model.predict_sky(p, t, planet) for p in draws]
        return (self._summarize([a[0] for a in evaluated], return_err),
                self._summarize([a[1] for a in evaluated], return_err))

# ---------- Optional, whole-dataset discrete model marginalization ----------
class ModelComparison:
    """One nested run for alternatives differing only in linear trend terms.

    Supply {name: Dataset}. Observations, nonlinear priors, orbit selection,
    time reference and RV trend pivot must match. Equal model probabilities
    are the default; these are explicit prior probabilities, not fitted weights.
    Dataset.fit() continues to fit a single specified model.

    By default parallax and RV trends are integrated jointly with the other
    eligible linear terms. Use sample_linear=('rv_slope', 'rv_quad') and
    marginalize_parallax=False for the 0.3 strategy. Priors are unchanged.
    Parallax integration requires the supported dark-companion K model.
    Optional fixed linear_loglike_floors accelerate negligible tails with an
    evidence-error bound checked when ComparisonResults is constructed.
    """
    def __init__(self, models, *, model_probabilities=None, out_folder=None,
                 sample_linear=(), marginalize_parallax=True,
                 linear_loglike_floors=None):
        if not isinstance(models, dict) or not models:
            raise ValueError('models must be a nonempty dictionary of named Datasets.')
        self.models = dict(models)
        for name, ds in self.models.items():
            _name(name)
            if not isinstance(ds, Dataset):
                raise TypeError('Each model must be a Dataset.')
        self.names = list(self.models)
        self.marginalize_parallax = bool(marginalize_parallax)
        self.linear_loglike_floors = None if linear_loglike_floors is None else dict(linear_loglike_floors)
        if self.linear_loglike_floors is not None:
            if (set(self.linear_loglike_floors) != set(self.names)
                    or not np.all(np.isfinite(list(self.linear_loglike_floors.values())))):
                raise ValueError('Provide one finite numerical log-likelihood floor per model.')
            self.linear_loglike_floors = {k: float(self.linear_loglike_floors[k]) for k in self.names}
        self.sample_linear = tuple(sample_linear)
        if self.linear_loglike_floors is not None and self.sample_linear:
            raise ValueError('Bounded integration requires sample_linear=().')
        if len(set(self.sample_linear)) != len(self.sample_linear) or set(self.sample_linear)-{'rv_slope','rv_quad','accra','accdec'}:
            raise ValueError('sample_linear must contain unique trend/acceleration labels.')
        if model_probabilities is None:
            model_probabilities = {name: 1/len(self.names) for name in self.names}
        if set(model_probabilities) != set(self.names):
            raise ValueError('Provide one prior probability for each model.')
        self.model_probabilities = {k: float(model_probabilities[k]) for k in self.names}
        prob = np.array(list(self.model_probabilities.values()))
        if not np.all(np.isfinite(prob)) or np.any(prob <= 0) or not np.isclose(prob.sum(), 1., atol=1e-12, rtol=0):
            raise ValueError('Model prior probabilities must be positive and sum to one.')
        self.out_folder = str(Path(out_folder).expanduser().resolve()) if out_folder else None
        self.ndim = max(ds.ndim for ds in self.models.values())
        self.make_likelihood()  # Validate before any sampler/output is created.

    def make_likelihood(self, rtol=1e-8):
        return _MixtureLikelihood(self, rtol=rtol)

    def fit(self, sampler='dynamic_dynesty', **kwargs):
        if sampler != 'dynamic_dynesty':
            raise ValueError("Use sampler='dynamic_dynesty'.")
        return DynestyRunner(self).run(**kwargs)

    def validate(self):
        return {k: ds.validate() for k, ds in self.models.items()}

    def to_dict(self):
        result = {'models': {k: ds.to_dict() for k, ds in self.models.items()},
                'model_order': self.names, 'model_probabilities': self.model_probabilities,
                'sample_linear': list(self.sample_linear)}
        # Omit new fields in legacy mode, preserving saved-fit fingerprints.
        if self.marginalize_parallax:
            result['marginalize_parallax'] = True
        if self.linear_loglike_floors is not None:
            result['linear_loglike_floors'] = self.linear_loglike_floors
        return result

    def fingerprint(self):
        return hashlib.sha256(_json_text(self.to_dict()).encode()).hexdigest()

    def save(self, folder=None):
        folder = Path(folder or self.out_folder)
        folder.mkdir(parents=True, exist_ok=True)
        _write_json(folder/'comparison.json', self.to_dict())


class _MixtureLikelihood:
    def __init__(self, comparison, rtol=1e-8):
        self.comparison = comparison
        self.adapters = []
        for ds in comparison.models.values():
            candidate = [f'mu_{i}' for i in ds.rv]
            if ds.astrometry: candidate += ['ra_off','dec_off','pmra','pmdec','accra','accdec']
            if ds.astrometry and comparison.marginalize_parallax: candidate += ['parallax']
            candidate += ['rv_slope','rv_quad']
            names = [k for k in candidate if k in ds.parameter_space.priors and k not in comparison.sample_linear
                     and not ds.parameter_space.priors[k].fixed]
            self.adapters.append(MarginalizedLikelihood(ds, names, rtol=rtol))
        ref = self.adapters[0]
        common = ref.parameter_space.to_dict()
        active_sampled = {}
        for a in self.adapters:
            for k in comparison.sample_linear:
                prior = a.parameter_space.priors.get(k)
                if prior is not None and not prior.fixed:
                    if k in active_sampled and active_sampled[k] != prior.to_dict():
                        raise ValueError('Sampled linear coordinates must use the same proper prior in all active models.')
                    active_sampled[k] = prior.to_dict()
        common.update(active_sampled)
        self.parameter_space = ParameterSpace(common, ref.dataset.rv, ref.dataset.astrometry,
            ref.parameter_space.ephemeris_correlations, astrometric_planets=ref.dataset.astrometric_planets)
        self.names = sorted(set().union(*(a.names for a in self.adapters)))
        linear = set(self.names) | {'rv_slope', 'rv_quad', 'accra', 'accdec'}
        nonlinear = {k: v for k, v in self.parameter_space.to_dict().items() if k not in linear}
        data = ref.dataset.to_dict().copy()
        data.pop('priors')
        self.log_prior = np.log(list(comparison.model_probabilities.values()))
        self.offsets = []
        self.group_keys = []
        self.indices = []
        self.sampled_coefficients = []
        # Differences at prior centres consist only of deterministic linear baselines.
        # Kepler's equation is evaluated once per proposal, shared by all models.
        baseline = None
        parallax_prior = ref.dataset.parameter_space.to_dict().get('parallax')
        for adapter in self.adapters:
            ds, ps = adapter.dataset, adapter.parameter_space
            if ds.parameter_space.to_dict().get('parallax') != parallax_prior:
                raise ValueError('Comparison requires identical parallax priors, including when marginalized.')
            other = ds.to_dict().copy()
            other.pop('priors')
            if _json_text(other) != _json_text(data):
                raise ValueError('Comparison requires identical data, orbit selections and reference epochs.')
            if ([k for k in ps.free_names if k not in comparison.sample_linear] !=
                [k for k in self.parameter_space.free_names if k not in comparison.sample_linear] or
                {k: v for k, v in ps.to_dict().items() if k not in linear} != nonlinear):
                raise ValueError('Comparison requires identical nonlinear parameters and normalized priors.')
            for key in ('rv_slope', 'rv_quad', 'accra', 'accdec'):
                if key in ps.free_names and key not in comparison.sample_linear:
                    raise ValueError('Comparison requires proper, supported marginalized priors for linear trends.')
            self.indices.append([self.parameter_space.free_names.index(k) for k in ps.free_names])
            self.sampled_coefficients.append({k:self.parameter_space.free_names.index(k) for k in comparison.sample_linear
                                              if k in ps.free_names})
            ph = ps.to_physical(ps.prior_transform(np.full(ps.ndim, .5)), derived=False)
            ph['orbits'] = {}
            for k in self.sampled_coefficients[-1]:
                ph[k] = 0.
                ph['input'][k] = 0.
            pred = ds.model.observed(ph)
            if baseline is None:
                baseline = pred
            self.offsets.append({kind: {inst: arr-baseline[kind][inst] for inst, arr in group.items()}
                                 for kind, group in pred.items()})
            priors = ds.parameter_space.to_dict()
            self.group_keys.append({kind: _json_text({k: priors.get(k, {'distribution':'fixed', 'hyperparameters':0.})
                for k in keys}) for kind, keys in {
                    'rv': [*[f'mu_{i}' for i in ds.rv], 'rv_slope', 'rv_quad'],
                    'ast': ['ra_off', 'pmra', 'dec_off', 'pmdec', 'accra', 'accdec', 'parallax']}.items()})
        self._peaks = {kind: sum(float(-.5*np.log(2*np.pi*d.yerr**2).sum()) for d in group.values())
                       for kind, group in [('rv', ref.dataset.rv), ('ast', ref.dataset.astrometry)]}
        self._floors = comparison.linear_loglike_floors
        for adapter in self.adapters:
            for block, kind in [(adapter.rv_block, 'rv'), (adapter.ast_block, 'ast')]:
                if block is not None:
                    block._own_logl_peak = self._peaks[kind]

    def _bounded_components(self, theta):
        """Joint finite-prior integrals with a certified tiny evidence error.

        Astrometry is evaluated first. A block is replaced by an UPPER bound
        only if every affected full model likelihood is below its fixed floor.
        Thus 0 <= Z_approx-Z_exact <= exp(floor) for each normalized model.
        Floors are numerical settings, never a truncation of physical priors.
        Postprocessing must verify the relative error against the new evidence.
        """
        ref = self.adapters[0]
        theta = np.asarray(theta)
        ph = ref.parameter_space.to_physical(theta[self.indices[0]], derived=False)
        pred = ref.dataset.model.observed(ph)
        adjusted = [{kind: {inst: arr+delta[kind][inst] for inst, arr in group.items()}
                     for kind, group in pred.items()} for delta in self.offsets]
        cache = {}
        self.last_bounds = []
        for kind in ('ast', 'rv'):
            for index, adapter in enumerate(self.adapters):
                key = (kind, self.group_keys[index][kind])
                if key in cache:
                    continue
                affected = [j for j, keys in enumerate(self.group_keys) if keys[kind] == key[1]]
                other = 'rv' if kind == 'ast' else 'ast'
                other_values = [self._peaks[other] if kind == 'ast'
                                else cache[('ast', self.group_keys[j]['ast'])] for j in affected]
                block = adapter.ast_block if kind == 'ast' else adapter.rv_block
                if block is not None:
                    block._loglike_floor = min(self._floors[self.comparison.names[j]] - v
                                              for j, v in zip(affected, other_values))
                    block._last_pruning = None
                cache[key] = adapter._evaluate(theta[self.indices[index]], predictions=adjusted[index], groups=(kind,))[0]
                if block is not None and block._last_pruning is not None:
                    self.last_bounds.append(dict(kind=kind, models=[self.comparison.names[j] for j in affected],
                                                 **block._last_pruning))
        return np.asarray([cache[('rv',k['rv'])] + cache[('ast',k['ast'])] for k in self.group_keys])

    def components(self, theta):
        try:
            if self._floors is not None:
                if self.comparison.sample_linear:
                    raise RuntimeError('Bounded integration requires sample_linear=().')
                return self._bounded_components(theta)
            ref = self.adapters[0]
            theta = np.asarray(theta)
            ph = ref.parameter_space.to_physical(theta[self.indices[0]], derived=False)
            pred = ref.dataset.model.observed(ph)
            vals, cached = [], {}
            for index, (adapter, delta, keys) in enumerate(zip(self.adapters, self.offsets, self.group_keys)):
                adjusted = {kind: {inst: arr+delta[kind][inst] for inst, arr in group.items()}
                            for kind, group in pred.items()}
                coefficients = self.sampled_coefficients[index]
                difference = {k: (theta[coefficients[k]] if k in coefficients else 0.)-
                                 (theta[self.sampled_coefficients[0][k]] if k in self.sampled_coefficients[0] else 0.)
                              for k in self.comparison.sample_linear}
                for inst,data in adapter.dataset.rv.items():
                    tau = adapter.dataset.model.trend_time(data.t)
                    adjusted['rv'][inst] += difference.get('rv_slope',0.)*tau + difference.get('rv_quad',0.)*tau**2
                for inst,data in adapter.dataset.astrometry.items():
                    adjusted['ast'][inst] += .5*(data.t/YEAR)**2*(difference.get('accra',0.)*np.sin(data.scan_angle)+difference.get('accdec',0.)*np.cos(data.scan_angle))
                value = 0.
                for kind, key in keys.items():
                    cache_key = (kind, key)
                    if cache_key not in cached:
                        try:
                            cached[cache_key] = adapter._evaluate(theta[self.indices[index]], predictions=adjusted, groups=(kind,))[0]
                        except (ValueError, FloatingPointError, OverflowError):
                            cached[cache_key] = -np.inf
                    value += cached[cache_key]
                vals.append(value)
            return np.asarray(vals)
        except (ValueError, FloatingPointError, OverflowError):
            return np.full(len(self.adapters), -np.inf)

    def loglike(self, theta):
        return float(special.logsumexp(self.log_prior+self.components(theta)))

    def loglike_blob(self, theta):
        ll = self.components(theta)
        return float(special.logsumexp(self.log_prior+ll)), ll


class ComparisonResults:
    """Conditional model posteriors and evidences from a shared nested run.

    The model table is conditional on the supplied data, noise model, proper
    parameter priors and model prior probabilities. Low conditional ESS or
    unstable modes warrant a dedicated fixed-model run, not a decisive claim.
    """
    def __init__(self, comparison, raw, *, provenance=None, seed=42):
        self.comparison, self.provenance, self.seed = comparison, copy.deepcopy(provenance or {}), seed
        self.raw = {k: np.asarray(v) for k, v in raw.items()
                    if isinstance(v, (np.ndarray, list, tuple, int, float, np.number))
                    and np.asarray(v).dtype.kind in 'biuf'}
        for key in ('samples', 'logl', 'logwt', 'logz', 'logzerr', 'blob'):
            if key not in self.raw:
                raise ValueError(f'Missing comparison nested result field {key}.')
        self.component_logl = self.raw['blob']
        if self.component_logl.shape != (len(self.raw['samples']), len(comparison.names)):
            raise ValueError('Component likelihood dimensions do not match comparison.')
        lp = np.log(list(comparison.model_probabilities.values()))
        self.log_responsibility = self.component_logl+lp-self.raw['logl'][:,None]
        self.log_weights = self.raw['logwt']-special.logsumexp(self.raw['logwt'])
        # dynesty can replace an invalid initial logL by -1e300 while its blob
        # remains -inf. Accept only demonstrably zero-posterior-weight rows;
        # retain the original raw arrays and strict checks everywhere else.
        sentinel = (np.all(np.isneginf(self.component_logl), axis=1)
                    & (self.raw['logl'] <= -1e299) & (self.raw['logwt'] <= -1e299)
                    & (np.exp(self.log_weights) == 0.))
        if not np.allclose(special.logsumexp(self.component_logl[~sentinel]+lp, axis=1),
                           self.raw['logl'][~sentinel], atol=1e-8, rtol=0):
            raise ValueError('Mixture likelihood identity failed.')
        self.log_responsibility[sentinel] = lp
        if np.any(sentinel):
            self.provenance['zero_likelihood_sentinel_reader'] = dict(
                count=int(sentinel.sum()), posterior_mass=0., raw_arrays_preserved=True)
        self.log_probabilities = special.logsumexp(self.log_weights[:,None]+self.log_responsibility, axis=0)
        self.logz = self.raw['logz'][-1]+self.log_probabilities-lp
        self.bootstrap_logz = None
        self.bootstrap_probabilities = None
        self._results = {}
        self.numerical_integration = self.validate_numerical_integration()

    def validate_numerical_integration(self, max_relative_error=1e-8):
        """Check optional tail bounds; this is not a sampler-convergence test.

        Each approximate evidence exceeds the exact finite-prior integral by
        at most exp(floor). Use a conservative ten-error margin on logZ. A
        failure requires tighter floors and a NEW fit, never changed priors.
        """
        if not 0 < max_relative_error < 1:
            raise ValueError('max_relative_error must be in (0, 1).')
        floors = self.comparison.linear_loglike_floors
        if floors is None:
            return {'tail_shortcut': False}
        error = float(self.raw['logzerr'][-1])
        margin = 10*error if np.isfinite(error) and error >= 0 else 10.
        log_fraction = np.array([floors[k] for k in self.comparison.names])-self.logz+margin
        # If delta/Zapprox <= f, delta/Zexact <= f/(1-f).
        threshold = np.log(max_relative_error/(1+max_relative_error))
        if not np.all(np.isfinite(log_fraction)) or np.any(log_fraction >= threshold):
            raise RuntimeError('Linear-integration tail bound is not negligible for all models. '
                               'Use tighter linear_loglike_floors in a new run; results not accepted.')
        fractions = np.exp(log_fraction)
        return {'tail_shortcut': True, 'logZ_margin': margin,
                'relative_evidence_bounds': dict(zip(self.comparison.names,
                                                     (fractions/(1-fractions)).tolist()))}

    def bootstrap(self, n=100, seed=73):
        """Nested-strand bootstrap, retaining cross-model evidence covariance.

        Estimates sampling uncertainty conditional on explored modes. It cannot
        diagnose modes that the sampler never visited; repeat runs remain useful.
        """
        from dynesty.utils import resample_run, Results
        if int(n) != n or n < 2:
            raise ValueError('Use at least two bootstrap replicates.')
        raw = Results(self.raw)
        rng = np.random.default_rng(seed)
        z, prob = [], []
        lp = np.log(list(self.comparison.model_probabilities.values()))
        for _ in range(int(n)):
            b, indices = resample_run(raw, rstate=rng, return_idx=True)
            logw = b.logwt-special.logsumexp(b.logwt)
            lprob = special.logsumexp(logw[:,None]+self.log_responsibility[indices], axis=0)
            z.append(b.logz[-1]+lprob-lp)
            prob.append(np.exp(lprob))
        self.bootstrap_logz, self.bootstrap_probabilities = np.array(z), np.array(prob)
        return self.model_table()

    def model_table(self):
        rows = []
        best = int(np.argmax(self.logz))
        for j, (name, ds) in enumerate(self.comparison.models.items()):
            lw = self.log_weights+self.log_responsibility[:,j]-self.log_probabilities[j]
            ess = 1/np.exp(2*lw).sum()
            row = dict(model=name, prior_probability=self.comparison.model_probabilities[name],
                       posterior_probability=float(np.exp(self.log_probabilities[j])), logZ=float(self.logz[j]),
                       delta_logZ=float(self.logz[j]-self.logz[best]), conditional_ESS=float(ess), n_parameters=ds.ndim,
                       logZ_error=np.nan, delta_logZ_error=np.nan, posterior_probability_error=np.nan)
            if self.bootstrap_logz is not None:
                row.update(logZ_error=float(self.bootstrap_logz[:,j].std(ddof=1)),
                           delta_logZ_error=float((self.bootstrap_logz[:,j]-self.bootstrap_logz[:,best]).std(ddof=1)),
                           posterior_probability_error=float(self.bootstrap_probabilities[:,j].std(ddof=1)))
            row['needs_followup'] = bool(ess < 500)
            rows.append(row)
        return pd.DataFrame(rows).set_index('model')

    def conditional(self, name, *, n_draws=6000, seed=None):
        """An ordinary FitResults for one model, with conditional linear draws.

        n_draws is a display/reconstruction size, NOT the effective sample size.
        Evidences in this product are reconstructed from the mixture; its raw
        trajectory must not be interpreted as an independent nested run.
        """
        if name not in self.comparison.models:
            raise KeyError(name)
        if int(n_draws) != n_draws or n_draws < 1:
            raise ValueError('n_draws must be positive.')
        seed = self.seed if seed is None else seed
        j = self.comparison.names.index(name)
        ds = self.comparison.models[name]
        mixture = self.comparison.make_likelihood(rtol=self.provenance.get('settings', {}).get('linear_rtol', 1e-8))
        adapter = mixture.adapters[j]
        reduced_samples = self.raw['samples'][:, mixture.indices[j]]
        logwt = self.raw['logwt']+self.component_logl[:,j]-self.raw['logl']
        weights = np.exp(logwt-special.logsumexp(logwt))
        if not np.all(np.isfinite(weights)):
            raise ValueError('This model has no usable posterior support.')
        selected = np.random.default_rng(seed).choice(len(weights), int(n_draws), p=weights)
        full = adapter.expand(reduced_samples[selected], seed=seed+1)
        ll = np.array([ds.likelihood.loglike(theta) for theta in full])
        err = (float(self.bootstrap_logz[:,j].std(ddof=1)) if self.bootstrap_logz is not None else float('nan'))
        raw = dict(samples=reduced_samples, logl=self.component_logl[:,j], logwt=logwt,
                   logz=np.full(len(weights), self.logz[j]), logzerr=np.full(len(weights), err))
        prov = copy.deepcopy(self.provenance)
        prov.update(comparison_sha256=self.comparison.fingerprint(), conditional_model=name,
                    evidence_note='Conditional evidence reconstructed from a shared mixture run.',
                    marginalization=dict(names=adapter.names, sampled_names=adapter.parameter_space.free_names,
                                         linear_rtol=adapter.rtol))
        result = FitResults(ds, raw, provenance=prov, seed=seed, full_samples=full, full_logl=ll)
        self._results[name] = result
        return result

    def save(self, folder=None):
        folder = Path(folder or self.comparison.out_folder)
        self.comparison.save(folder)
        arrays = {f'raw__{k}': v for k, v in self.raw.items()}
        if self.bootstrap_logz is not None:
            arrays.update(bootstrap_logz=self.bootstrap_logz, bootstrap_probabilities=self.bootstrap_probabilities)
        tmp = folder/'posterior.tmp.npz'
        np.savez_compressed(tmp, **arrays)
        tmp.replace(folder/'posterior.npz')
        _write_json(folder/'results.json', dict(format_version=2, kind='model_comparison',
                    romeo_version=__version__, seed=self.seed, provenance=self.provenance,
                    comparison_sha256=self.comparison.fingerprint(), posterior_sha256=_sha256(folder/'posterior.npz')))
        self.model_table().to_csv(folder/'model_comparison.tsv', sep='\t')
        return folder

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder/'results.json').read_text())
        if meta.get('format_version') != 2 or meta.get('kind') != 'model_comparison':
            raise ValueError('Not a supported comparison result.')
        cfg = json.loads((folder/'comparison.json').read_text())
        comp = ModelComparison({k: Dataset.from_dict(cfg['models'][k]) for k in cfg['model_order']},
                               model_probabilities=cfg['model_probabilities'], out_folder=folder,
                               sample_linear=cfg.get('sample_linear', ()),
                               marginalize_parallax=cfg.get('marginalize_parallax', False),
                               linear_loglike_floors=cfg.get('linear_loglike_floors'))
        if comp.fingerprint() != meta['comparison_sha256'] or _sha256(folder/'posterior.npz') != meta['posterior_sha256']:
            raise ValueError('Comparison data/prior/posterior integrity check failed.')
        with np.load(folder/'posterior.npz', allow_pickle=False) as f:
            result = cls(comp, {k[5:]: f[k].copy() for k in f.files if k.startswith('raw__')},
                         seed=meta['seed'], provenance=meta['provenance'])
            if 'bootstrap_logz' in f:
                result.bootstrap_logz = f['bootstrap_logz'].copy()
                result.bootstrap_probabilities = f['bootstrap_probabilities'].copy()
        if meta.get('provenance', {}).get('code_sha256', _sha256(__file__)) != _sha256(__file__):
            warnings.warn('Comparison produced by a different ROMEO version; evaluation uses current code.', RuntimeWarning)
        return result

