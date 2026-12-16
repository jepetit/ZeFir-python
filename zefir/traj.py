"""Back-trajectory analyses: PSCF, CWT, CF, multisite merging, map comparison.

Port of Run_TrajA(), Run_MS(), CompareMaps() and the zone tools
(IntegratedMeanFromMarquee, EdgeIntegratedMeanFromMarquee, TravelTimefromMarquee).

Grid: longitudes -180 → 360, latitudes -90 → 90, step ``cell_size``;
each hourly trajectory endpoint increments the cell that contains it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from .filters import data_mask
from .io import Trajectory, read_tdump, traj_filename

LAT0, LATMAX, LON0, LONMAX = -90.0, 90.0, -180.0, 360.0


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class CutOff:
    """Trajectory cut-off criteria (TrajCutOff panel)."""
    rain: bool = False
    rain_threshold: float = 1.0      # mm/h: cut the trajectory where it is first exceeded
    altitude: bool = False
    altitude_threshold: float = 0.0  # m: cut where it is first exceeded
    pbl: bool = False                # skip the trajectory if its arrival height > MIXDEPTH
    max_duration: int = 0            # max number of endpoints (0 = all)


@dataclass
class Weighting:
    """Weighting function of the trajectory density log10(n+1)."""
    kind: str = "discrete"           # "discrete" or "sigmoidal"
    coefs: tuple = (1.0, 0.725, 0.475, 0.175)
    limits: tuple = (0.85, 0.6, 0.35)
    sig_a: float = 10.0
    sig_b: float = 0.5
    sig_c: float = 0.0

    def __call__(self, log_n: np.ndarray) -> np.ndarray:
        tmax = np.nanmax(log_n)
        if self.kind == "discrete":
            c1, c2, c3, c4 = self.coefs
            l1, l2, l3 = self.limits
            wf = np.full(log_n.shape, c1, dtype=float)
            wf[log_n < l1 * tmax] = c2
            wf[log_n < l2 * tmax] = c3
            wf[log_n < l3 * tmax] = c4
            return wf
        if self.kind == "sigmoidal":
            a, b, c = self.sig_a, self.sig_b, self.sig_c
            return ((1 / (1 + np.exp(-a * (log_n / tmax - b)))) + c) / (c + 1)
        raise ValueError(f"Unknown weighting type: {self.kind}")


@dataclass
class TrajResult:
    """Result of a trajectory analysis (equivalent of a root:ZeFir:results:RunX folder)."""
    method: str
    lon: np.ndarray               # lower cell edges (as Igor's SetScale/P)
    lat: np.ndarray
    result: np.ndarray            # Result_mx, shape (n_lon, n_lat)
    traj_density: np.ndarray      # TrajD_mx = log10(n+1)
    n: np.ndarray                 # number of trajectory endpoints per cell
    m: np.ndarray                 # numerator: m (PSCF), sum of c (CWT), sum of log10 c (CF)
    weight: np.ndarray            # WeightF
    cell_size: float
    site: tuple | None = None     # (lat, lon)
    c_crit: float | None = None
    flags: pd.DataFrame | None = None   # per date: conc, missing, rain, altitude, pbl
    params: dict = field(default_factory=dict)
    pollutant: str = ""

    @property
    def extent(self):
        return (self.lon[0], self.lon[-1] + self.cell_size, self.lat[0], self.lat[-1] + self.cell_size)

    def cell_centers(self):
        return self.lon + self.cell_size / 2, self.lat + self.cell_size / 2

    def to_netcdf(self, path):
        import xarray as xr
        lonc, latc = self.cell_centers()
        ds = xr.Dataset(
            {k: (("lon", "lat"), getattr(self, k)) for k in ("result", "traj_density", "n", "m", "weight")},
            coords={"lon": lonc, "lat": latc}, attrs={"method": self.method, "pollutant": self.pollutant})
        ds.to_netcdf(path)


# ---------------------------------------------------------------------------
# Loading and cut-offs
# ---------------------------------------------------------------------------

def _first_rising_cross(y, level):
    """Index of the first point after the first crossing of ``level`` if that crossing is rising
    (behaviour of FindLevel + V_rising test), else None."""
    y = np.asarray(y, dtype=float)
    above = y >= level
    if len(y) < 2:
        return None
    changes = np.nonzero(above[1:] != above[:-1])[0]
    if len(changes) == 0:
        return None
    j = changes[0]
    return j + 1 if above[j + 1] else None


def apply_cutoff(traj: Trajectory, cutoff: CutOff):
    """Apply the cut-off criteria. Returns (cut DataFrame, or None if skipped, flags)."""
    df = traj.data
    flags = {"pbl": False, "rain": False, "altitude": False}
    if cutoff.pbl:
        if "MIXDEPTH" in df.columns:
            if df["height"].iloc[0] > df["MIXDEPTH"].iloc[0]:
                flags["pbl"] = True
                return None, flags
    if cutoff.max_duration and cutoff.max_duration < len(df):
        df = df.iloc[: cutoff.max_duration]
    if cutoff.rain:
        rain = df["RAINFALL"].to_numpy() if "RAINFALL" in df.columns else np.zeros(len(df))
        k = _first_rising_cross(rain, cutoff.rain_threshold)
        if k is not None:
            df = df.iloc[:k]
            flags["rain"] = True
    if len(df) <= 2:
        return None, flags
    if cutoff.altitude:
        k = _first_rising_cross(df["height"].to_numpy(), cutoff.altitude_threshold)
        if k is not None:
            df = df.iloc[:k]
            flags["altitude"] = True
    if len(df) <= 2:
        return None, flags
    return df, flags


def load_trajectories(dates, folder: str, prefix: str, ext: str = "", min_bytes: int = 1000,
                      cache: dict | None = None):
    """Load the trajectory of each date. Returns a list (Trajectory or None).

    ``cache``: dictionary reused between calls to avoid re-reading files
    (key = path, invalidated if the file was modified).
    """
    out = []
    for d in pd.DatetimeIndex(dates):
        path = os.path.join(folder, traj_filename(d, prefix, ext))
        if not os.path.isfile(path) or os.path.getsize(path) < min_bytes:
            out.append(None)
            continue
        if cache is not None:
            mtime = os.path.getmtime(path)
            hit = cache.get(path)
            if hit is not None and hit[0] == mtime:
                out.append(hit[1])
                continue
        try:
            t = read_tdump(path)
        except Exception:
            t = None
        if cache is not None:
            cache[path] = (os.path.getmtime(path), t)
        out.append(t)
    return out


def enlarge_dates(dates, conc, offsets_hours):
    """Duplicate each measurement over several arrival hours (Enlarge_W in Igor)."""
    offsets_hours = np.atleast_1d(offsets_hours)
    if len(offsets_hours) <= 1:
        return pd.DatetimeIndex(dates), np.asarray(conc, dtype=float)
    dates = pd.DatetimeIndex(dates)
    new_d = (dates.values[:, None] + (offsets_hours * 3600e9).astype("timedelta64[ns]")[None, :]).ravel()
    new_c = np.repeat(np.asarray(conc, dtype=float), len(offsets_hours))
    return pd.DatetimeIndex(new_d), new_c


# ---------------------------------------------------------------------------
# Smoothing (Igor's Smooth: binomial smoothing)
# ---------------------------------------------------------------------------

def binomial_smooth(a: np.ndarray, passes: int) -> np.ndarray:
    """Binomial smoothing (repeated 1-2-1 kernel) along both dimensions."""
    out = np.asarray(a, dtype=float).copy()
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(int(passes)):
        out = ndimage.convolve1d(out, k, axis=0, mode="reflect")
        out = ndimage.convolve1d(out, k, axis=1, mode="reflect")
    return out


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def _crop_indices(zone, cell):
    if zone is None or all(z == 0 for z in zone):
        zone = (LON0, LONMAX, LAT0, LATMAX)
    lon0, lonmax, lat0, latmax = zone
    i0, i1 = int((lon0 - LON0) / cell), int((lonmax - LON0) / cell)
    j0, j1 = int((lat0 - LAT0) / cell), int((latmax - LAT0) / cell)
    return zone, slice(i0, i1 + 1), slice(j0, j1 + 1)


def traj_analysis(dates, conc, folder, prefix, *, method="PSCF", ext="",
                  threshold_mode="percentile", percentile=75, c_crit=None,
                  cell_size=0.5, zone=None, cutoff: CutOff | None = None,
                  weighting: Weighting | None = None, smooth=0, enlarge_hours=None,
                  trajectories=None, cache=None, pollutant="", dispersion=0.0,
                  dispersion_samples=100, dispersion_seed=None, dispersion_isotropic=False,
                  **filters) -> TrajResult:
    """PSCF, CWT or CF (Run_TrajA).

    - ``dates``, ``conc``: concentration time series at the receptor site;
    - ``folder``, ``prefix``, ``ext``: files ``prefix + yymmddhh + ext``;
    - PSCF: threshold ``c_crit`` (``threshold_mode="manual"``) or percentile;
    - ``zone``: (lon_min, lon_max, lat_min, lat_max) of the map;
    - ``cutoff``: :class:`CutOff`; ``weighting``: :class:`Weighting` (None = no weighting);
    - ``smooth``: number of binomial smoothing passes (f_smooth);
    - ``enlarge_hours``: hour offsets used to duplicate each measurement (e.g. [-1, 0, 1]);
    - ``trajectories``: preloaded list (same order as the filtered dates), optional;
    - ``cache``: dictionary of already-read files (see :func:`load_trajectories`);
    - ``dispersion``: growth rate (degrees per hour) of the uncertainty along the trajectory
      (0 = off). Each endpoint is replaced by ``dispersion_samples`` random positions drawn from
      a Gaussian centred on it, with a standard deviation of ``dispersion × hours since
      arrival`` (in degrees, independently in latitude and longitude), each sample counting as
      one endpoint (as in the commented-out code of RunTraj in ZeFir for Igor). Cell counts ``n``
      are then in samples. ``dispersion_seed``: random seed (None = new random draw, the seed
      used is stored in ``params["dispersion_seed"]`` so the run can be repeated).
      ``dispersion_isotropic``: if True, the longitude spread is divided by cos(latitude) so the
      spread is the same in kilometres in every direction (Igor: same spread in degrees).
    """
    method = method.upper()
    if method not in ("PSCF", "CWT", "CF"):
        raise ValueError("method must be PSCF, CWT or CF")
    cutoff = cutoff or CutOff()
    conc = np.asarray(conc, dtype=float)
    m = data_mask(dates, conc, **filters)
    d_use, c_use = pd.DatetimeIndex(dates)[m], conc[m]
    if enlarge_hours is not None:
        d_use, c_use = enlarge_dates(d_use, c_use, enlarge_hours)

    if method == "PSCF":
        if threshold_mode == "percentile":
            c_crit = float(np.percentile(c_use, percentile))
        elif c_crit is None:
            raise ValueError("PSCF: give c_crit or use threshold_mode='percentile'")

    nlon, nlat = int((LONMAX - LON0) / cell_size), int((LATMAX - LAT0) / cell_size)
    n = np.zeros((nlon, nlat))
    mm = np.zeros((nlon, nlat))
    s_c = np.zeros((nlon, nlat))
    s_log = np.zeros((nlon, nlat))
    trajs = trajectories if trajectories is not None else load_trajectories(d_use, folder, prefix, ext, cache=cache)
    flags = pd.DataFrame({"conc": c_use, "missing": False, "rain": False, "altitude": False,
                          "pbl": False}, index=d_use)
    site = None
    disp = float(dispersion or 0)
    if disp > 0:
        if dispersion_seed is None:
            dispersion_seed = int(np.random.SeedSequence().generate_state(1)[0])
        rng = np.random.default_rng(dispersion_seed)
        ns = int(dispersion_samples)
    for i, tr in enumerate(trajs):
        if tr is None or len(tr) == 0:
            flags.iloc[i, flags.columns.get_loc("missing")] = True
            continue
        if site is None:
            site = (tr.lat[0], tr.lon[0])
        df, f = apply_cutoff(tr, cutoff)
        for k, v in f.items():
            flags.iloc[i, flags.columns.get_loc(k)] = v
        if df is None:
            continue
        lat_p, lon_p = df["lat"].to_numpy(), df["lon"].to_numpy()
        if disp > 0:
            # hours since arrival: |age| from the tdump file, or the endpoint index
            hours = np.abs(df["age"].to_numpy()) if "age" in df.columns else np.arange(len(df), dtype=float)
            sig = (disp * hours)[:, None]
            sig_lon = sig
            if dispersion_isotropic:   # same spread in km: wider in degrees of longitude at high latitude
                sig_lon = sig / np.maximum(np.cos(np.deg2rad(lat_p)), 0.05)[:, None]
            lat_new = (lat_p[:, None] + sig * rng.standard_normal((len(df), ns))).ravel()
            lon_p = (lon_p[:, None] + sig_lon * rng.standard_normal((len(df), ns))).ravel()
            lat_p = lat_new
        ilat = np.floor((lat_p - LAT0) / cell_size).astype(int)
        ilon = np.floor((lon_p - LON0) / cell_size).astype(int)
        ok = (ilat >= 0) & (ilat < nlat) & (ilon >= 0) & (ilon < nlon)
        ilat, ilon = ilat[ok], ilon[ok]
        c = c_use[i]
        np.add.at(n, (ilon, ilat), 1)
        np.add.at(s_c, (ilon, ilat), c)
        if c > 0:
            np.add.at(s_log, (ilon, ilat), np.log10(c))
        if method == "PSCF" and c > c_crit:
            np.add.at(mm, (ilon, ilat), 1)

    zone, si, sj = _crop_indices(zone, cell_size)
    n_z = n[si, sj]
    num = {"PSCF": mm, "CWT": s_c, "CF": s_log}[method][si, sj]
    with np.errstate(invalid="ignore", divide="ignore"):
        res = num / n_z
        if method == "CF":
            res = 10 ** res
    res[~np.isfinite(res)] = 0.0
    log_n = np.log10(n_z + 1)
    wf = weighting(log_n) if weighting is not None else np.ones_like(log_n)
    res = res * wf
    if smooth:
        res = binomial_smooth(res, smooth)
        log_n = binomial_smooth(log_n, smooth)
    empty = log_n <= 0.05
    res[empty] = 0.0
    log_n[empty] = 0.0
    lon = zone[0] + np.arange(n_z.shape[0]) * cell_size
    lat = zone[2] + np.arange(n_z.shape[1]) * cell_size
    return TrajResult(method, lon, lat, res, log_n, n_z, num, wf, cell_size, site,
                      c_crit if method == "PSCF" else None, flags,
                      dict(folder=folder, prefix=prefix, ext=ext, zone=zone, cutoff=cutoff, weighting=weighting,
                           smooth=smooth, percentile=percentile, threshold_mode=threshold_mode,
                           dispersion=disp, dispersion_samples=dispersion_samples if disp > 0 else None,
                           dispersion_seed=dispersion_seed if disp > 0 else None,
                           dispersion_isotropic=bool(dispersion_isotropic) if disp > 0 else None,
                           **filters), pollutant)


def pscf(*a, **k):
    return traj_analysis(*a, method="PSCF", **k)


def cwt(*a, **k):
    return traj_analysis(*a, method="CWT", **k)


def cf(*a, **k):
    return traj_analysis(*a, method="CF", **k)


# ---------------------------------------------------------------------------
# Multisite merging and comparison
# ---------------------------------------------------------------------------

def multisite_merge(results: list[TrajResult], *, normalize=False,
                    weighting: Weighting | None = None, smooth=0) -> TrajResult:
    """Multisite merging (Run_MS): Σm / Σn over results sharing the same grid.

    The result is treated as CF (10^(Σm/Σn)) only if all analyses are CF.
    """
    ref = results[0]
    for r in results[1:]:
        if r.n.shape != ref.n.shape or r.cell_size != ref.cell_size or r.lon[0] != ref.lon[0] or r.lat[0] != ref.lat[0]:
            raise ValueError("Results have incompatible grids")
    tot_n = sum(r.n for r in results)
    tot_m = sum((r.m / np.max(r.m)) if normalize else r.m for r in results)
    with np.errstate(invalid="ignore", divide="ignore"):
        res = tot_m / tot_n
        if all(r.method == "CF" for r in results):
            res = 10 ** res
    res[~np.isfinite(res)] = 0.0
    log_n = np.log10(tot_n + 1)
    wf = weighting(log_n) if weighting is not None else np.ones_like(log_n)
    res = res * wf
    if smooth:
        res = binomial_smooth(res, smooth)
        log_n = binomial_smooth(log_n, smooth)
    sites = [r.site for r in results]
    return TrajResult("MultiSite Merging", ref.lon, ref.lat, res, log_n, tot_n, tot_m, wf,
                      ref.cell_size, sites, params=dict(normalize=normalize))


@dataclass
class Comparison:
    spearman: float
    pearson: float
    difference: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    cell_size: float


def compare_maps(a: TrajResult, b: TrajResult, mode="absolute") -> Comparison:
    """Compare two maps (CompareMaps): Spearman and Pearson correlations and difference a − b."""
    if a.result.shape != b.result.shape or a.cell_size != b.cell_size or a.lon[0] != b.lon[0] or a.lat[0] != b.lat[0]:
        raise ValueError("Incompatible dimensions")
    m1, m2 = a.result.astype(float), b.result.astype(float)
    if mode.lower().startswith("norm"):
        m1, m2 = m1 / m1.max(), m2 / m2.max()
    rs = stats.spearmanr(m1.ravel(), m2.ravel()).statistic
    r = stats.pearsonr(m1.ravel(), m2.ravel()).statistic
    return Comparison(float(rs), float(r), m1 - m2, a.lon, a.lat, a.cell_size)


# ---------------------------------------------------------------------------
# Zone tools (former "GraphMarquee" menus)
# ---------------------------------------------------------------------------

def _zone_slices(res: TrajResult, lon_min, lon_max, lat_min, lat_max, ceil=False):
    f = np.ceil if ceil else (lambda x: x)
    i0 = int((f(lon_min) - res.lon[0]) / res.cell_size)
    i1 = int((f(lon_max) - res.lon[0]) / res.cell_size)
    j0 = int((f(lat_min) - res.lat[0]) / res.cell_size)
    j1 = int((f(lat_max) - res.lat[0]) / res.cell_size)
    return slice(max(i0, 0), i1), slice(max(j0, 0), j1)


def zone_mean(res: TrajResult, lon_min, lon_max, lat_min, lat_max) -> float:
    """Mean of the map over a zone (IntegratedMeanFromMarquee)."""
    si, sj = _zone_slices(res, lon_min, lon_max, lat_min, lat_max)
    return float(np.mean(res.result[si, sj]))


def _isodata_threshold(x):
    x = x[np.isfinite(x)]
    t = x.mean()
    for _ in range(100):
        lo, hi = x[x <= t], x[x > t]
        if len(lo) == 0 or len(hi) == 0:
            break
        nt = (lo.mean() + hi.mean()) / 2
        if abs(nt - t) < 1e-12:
            break
        t = nt
    return t


def zone_edge_mean(res: TrajResult, lon_min, lon_max, lat_min, lat_max):
    """Automatic detection of the source area inside a rectangle (EdgeIntegratedMeanFromMarquee).

    Iterative (isodata) threshold on the sub-map, then mean of the cells above the
    threshold and their share (%) of the whole map total. Returns (mean, percent, mask).
    """
    si, sj = _zone_slices(res, lon_min, lon_max, lat_min, lat_max, ceil=True)
    sj = slice(sj.start, sj.stop + 1)
    si = slice(si.start, si.stop + 1)
    sub = res.result[si, sj]
    t = _isodata_threshold(sub.ravel())
    mask = sub > t
    mean = float(sub[mask].mean()) if mask.any() else np.nan
    pct = float(100 * sub[mask].sum() / res.result.sum())
    full = np.zeros(res.result.shape, bool)
    full[si, sj] = mask
    return mean, pct, full


def travel_time(trajectories, lon_min, lon_max, lat_min, lat_max) -> pd.Series:
    """Time (in trajectory steps, i.e. hours) before the first passage through the zone
    (TravelTimefromMarquee). NaN if the trajectory never crosses it."""
    out = []
    for tr in trajectories:
        if tr is None:
            out.append(np.nan)
            continue
        inside = ((tr.lat >= lat_min) & (tr.lat <= lat_max) & (tr.lon >= lon_min) & (tr.lon <= lon_max))
        idx = np.nonzero(inside)[0]
        out.append(float(idx[0]) if len(idx) else np.nan)
    return pd.Series(out, name="travel_time_h")
