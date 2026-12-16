"""Wind analyses: NWR, SWIM, SWIM-2, pollution rose, Openair (through R).

Port of Run_WindA(), Run_SWIM(), Run_PolRose(), Openair() and
Suggest_Smoothing() from ZeFir v4 (Igor Pro).

Conventions kept from Igor:
- directions are in degrees (0 = North, clockwise);
- with ``ws_unit="m/s"``, speeds are multiplied by 3.6 (km/h) AFTER the
  ``ws_min`` threshold is applied (so ``ws_min`` is in the input unit);
- grids are: angles 0, res, ..., < 360; speeds 0, res, ..., < max_speed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .filters import data_mask

_DEG = np.pi / 180.0
_INV_SQRT_2PI = 0.3989422804014326779399460599343


@dataclass
class WindResult:
    """Result of an NWR/SWIM analysis: [angle, speed] matrices."""
    method: str
    angle: np.ndarray            # degrees, grid centres
    speed: np.ndarray            # km/h (or input unit if not converted)
    conc: np.ndarray             # estimated concentration, shape (n_angle, n_speed)
    jp: np.ndarray               # joint probability, same shape
    n_points: int
    params: dict = field(default_factory=dict)
    pollutant: str = ""

    def to_dataframe(self) -> pd.DataFrame:
        a, s = np.meshgrid(self.angle, self.speed, indexing="ij")
        return pd.DataFrame({"angle": a.ravel(), "speed": s.ravel(),
                             "conc": self.conc.ravel(), "jp": self.jp.ravel()})


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def epanechnikov(x):
    """Epanechnikov kernel (Kernel2 in Igor)."""
    x = np.asarray(x, dtype=float)
    return np.maximum(0.75 * (1.0 - x * x), 0.0)


def _grid(angular_res, radial_res, max_speed):
    if not angular_res or not radial_res or not max_speed:
        raise ValueError("Check the resolutions: angular_res, radial_res and max_speed must be > 0")
    angle = np.arange(int(360 / angular_res)) * float(angular_res)
    speed = np.arange(int(max_speed / radial_res)) * float(radial_res)
    return angle, speed


def _angular_distance(angles_rad, wd_rad):
    """Angular distance (rad) between each grid angle and each observation: (n_angle, n_obs)."""
    c = (np.cos(angles_rad)[:, None] * np.cos(wd_rad)[None, :]
         + np.sin(angles_rad)[:, None] * np.sin(wd_rad)[None, :])
    return np.arccos(np.clip(c, -1.0, 1.0))


def prepare_wind_data(dates, conc, ws, wd, *, ws_unit="km/h", ws_min=0.0,
                      ws_std=None, wd_std=None, **filters):
    """Filter the data as ZeFir does (DataFilter + wind NaNs + speed threshold)."""
    conc = np.asarray(conc, dtype=float)
    ws = np.asarray(ws, dtype=float)
    wd = np.asarray(wd, dtype=float)
    m = data_mask(dates, conc, **filters)
    m &= np.isfinite(ws) & np.isfinite(wd)
    extra = {}
    for name, arr in (("ws_std", ws_std), ("wd_std", wd_std)):
        if arr is not None:
            arr = np.asarray(arr, dtype=float)
            m &= np.isfinite(arr)
            extra[name] = arr
    with np.errstate(invalid="ignore"):
        m &= ~(ws < ws_min)
    out = {"dates": pd.DatetimeIndex(dates)[m], "conc": conc[m], "ws": ws[m], "wd": wd[m]}
    for name, arr in extra.items():
        out[name] = arr[m]
    if ws_unit == "m/s":
        out["ws"] = out["ws"] * 3.6
        if "ws_std" in out:
            out["ws_std"] = out["ws_std"] * 3.6
    if len(out["conc"]) == 0:
        raise ValueError("No data left after filtering")
    return out


def _finalize(conc_mx, jp_mx, ws_min, radial_res):
    # jp NaNs -> value of the previous row (as in Igor)
    for i in range(1, jp_mx.shape[0]):
        bad = np.isnan(jp_mx[i])
        jp_mx[i, bad] = jp_mx[i - 1, bad]
    low = jp_mx < 1e-5
    conc_mx[low] = 0.0
    jp_mx[low] = 0.0
    # Igor: mx[][0, ws_min/radial_res] = 0 (the speed-0 column is always set to 0)
    jmax = int(ws_min / radial_res)
    conc_mx[:, : jmax + 1] = 0.0
    jp_mx[:, : jmax + 1] = 0.0
    return conc_mx, jp_mx


def suggest_smoothing(wd, ws=None):
    """Suggested smoothing coefficients (Yamartino method), as Suggest_Smoothing().

    Returns (K1 in degrees, K2); K2 is None if ``ws`` is not given.
    The data must already be filtered (NaNs and speed threshold removed).
    """
    wd = np.asarray(wd, dtype=float)
    n = len(wd)
    sa = np.sin(wd * _DEG).mean()
    ca = np.cos(wd * _DEG).mean()
    e = np.sqrt(max(0.0, 1 - (ca ** 2 + sa ** 2)))
    wd_dev = np.arcsin(e) * (1 + ((2 / np.sqrt(3)) - 1) * e ** 3)
    k1 = float(f"{(180 / np.pi) * 1.06 * wd_dev * n ** -0.2:.4g}")
    if ws is None:
        return k1, None
    ws = np.asarray(ws, dtype=float)
    ws_dev = np.sqrt((np.sum(ws * ws) - np.sum(ws) ** 2 / n) / n)
    k2 = float(f"{10 * 1.06 * ws_dev * n ** -0.2:.3g}")
    return k1, k2


# ---------------------------------------------------------------------------
# NWR / SWIM-2
# ---------------------------------------------------------------------------

def _nwr_core(conc, ws, wd, angle, speed, k1, k2):
    wds = wd * _DEG
    d = _angular_distance(angle * _DEG, wds) / (k1 * _DEG)          # (A, N)
    g = np.exp(-0.5 * d * d) * _INV_SQRT_2PI                        # Gaussian angular kernel
    ks = epanechnikov((speed[None, :] - ws[:, None]) / k2)          # (N, S)
    num = (g * conc[None, :]) @ ks                                  # (A, S)
    den = g @ ks
    with np.errstate(invalid="ignore", divide="ignore"):
        conc_mx = num / den
        jp_mx = den / (len(conc) * k1 * k2)
    return conc_mx, jp_mx


def nwr(dates, conc, ws, wd, *, angular_res=5, radial_res=0.5, max_speed=30,
        k1=None, k2=None, ws_unit="km/h", ws_min=0.0, pollutant="", **filters) -> WindResult:
    """Nonparametric wind regression (NWR), as Run_WindA() with TypeOfWindA="NWR".

    ``k1`` (degrees) and ``k2`` (same unit as the speed after conversion) are the
    smoothing parameters. If None, they are estimated with suggest_smoothing().
    ``filters``: arguments of :func:`zefir.filters.data_mask` (season, conc_min, start...).
    """
    d = prepare_wind_data(dates, conc, ws, wd, ws_unit=ws_unit, ws_min=ws_min, **filters)
    if k1 is None or k2 is None:
        raw = prepare_wind_data(dates, conc, ws, wd, ws_unit="km/h", ws_min=ws_min, **filters)
        s1, s2 = suggest_smoothing(raw["wd"], raw["ws"])
        k1 = s1 if k1 is None else k1
        k2 = s2 if k2 is None else k2
    angle, speed = _grid(angular_res, radial_res, max_speed)
    conc_mx, jp_mx = _nwr_core(d["conc"], d["ws"], d["wd"], angle, speed, k1, k2)
    conc_mx, jp_mx = _finalize(conc_mx, jp_mx, ws_min, radial_res)
    return WindResult("NWR", angle, speed, conc_mx, jp_mx, len(d["conc"]),
                      dict(angular_res=angular_res, radial_res=radial_res, max_speed=max_speed,
                           k1=k1, k2=k2, ws_unit=ws_unit, ws_min=ws_min, **filters), pollutant)


def swim2(dates, conc, ws, wd, wd_std, *, angular_res=5, radial_res=0.5, max_speed=30,
          k1=None, k2=None, ws_unit="km/h", ws_min=0.0, pollutant="", **filters) -> WindResult:
    """SWIM-2: NWR on concentrations weighted by c·ws/σθ (Run_WindA, "SWIM-2").

    Weight: w = (c·ws / max(c·ws)) / σθ × median(σθ).
    """
    d = prepare_wind_data(dates, conc, ws, wd, ws_unit=ws_unit, ws_min=ws_min,
                          wd_std=wd_std, **filters)
    if k1 is None or k2 is None:
        raw = prepare_wind_data(dates, conc, ws, wd, ws_unit="km/h", ws_min=ws_min,
                                wd_std=wd_std, **filters)
        s1, s2 = suggest_smoothing(raw["wd"], raw["ws"])
        k1 = s1 if k1 is None else k1
        k2 = s2 if k2 is None else k2
    w = d["conc"] * d["ws"]
    w = w / np.max(w)
    w = w / d["wd_std"]
    w = w * np.median(d["wd_std"])
    cw = d["conc"] * w
    angle, speed = _grid(angular_res, radial_res, max_speed)
    conc_mx, jp_mx = _nwr_core(cw, d["ws"], d["wd"], angle, speed, k1, k2)
    conc_mx, jp_mx = _finalize(conc_mx, jp_mx, ws_min, radial_res)
    return WindResult("SWIM-2", angle, speed, conc_mx, jp_mx, len(cw),
                      dict(angular_res=angular_res, radial_res=radial_res, max_speed=max_speed,
                           k1=k1, k2=k2, ws_unit=ws_unit, ws_min=ws_min, **filters), pollutant)


# ---------------------------------------------------------------------------
# SWIM
# ---------------------------------------------------------------------------

def swim(dates, conc, ws, wd, ws_std, wd_std, *, angular_res=5, radial_res=0.5,
         max_speed=30, ws_unit="km/h", ws_min=0.0, pollutant="", **filters) -> WindResult:
    """SWIM (Run_SWIM): kernels whose widths are given by σθ and σws of each observation.

    Reproduces Igor exactly, including the angular kernel exp(-0.5·Δθ²/σθ)
    where σθ (in radians) is not squared.
    """
    d = prepare_wind_data(dates, conc, ws, wd, ws_unit=ws_unit, ws_min=ws_min,
                          ws_std=ws_std, wd_std=wd_std, **filters)
    angle, speed = _grid(angular_res, radial_res, max_speed)
    dang = _angular_distance(angle * _DEG, d["wd"] * _DEG)                       # (A, N)
    g = np.exp(-0.5 * dang * dang / (d["wd_std"][None, :] * _DEG)) * _INV_SQRT_2PI
    ks = epanechnikov((speed[None, :] - d["ws"][:, None]) / d["ws_std"][:, None])  # (N, S)
    cw = d["conc"] / (d["wd_std"] * d["ws_std"])
    num = (g * cw[None, :]) @ ks
    den = g @ ks
    with np.errstate(invalid="ignore", divide="ignore"):
        conc_mx = num / den
        jp_mx = den / len(d["conc"])
    # For SWIM, Igor does not replace jp NaNs with the previous row
    low = jp_mx < 1e-5
    conc_mx[low] = 0.0
    jp_mx[low] = 0.0
    jmax = int(ws_min / radial_res)
    conc_mx[:, : jmax + 1] = 0.0
    jp_mx[:, : jmax + 1] = 0.0
    return WindResult("SWIM", angle, speed, conc_mx, jp_mx, len(cw),
                      dict(angular_res=angular_res, radial_res=radial_res, max_speed=max_speed,
                           ws_unit=ws_unit, ws_min=ws_min, **filters), pollutant)


# ---------------------------------------------------------------------------
# Pollution rose
# ---------------------------------------------------------------------------

@dataclass
class RoseResult:
    angle_centers: np.ndarray      # degrees (first sector centred on 0)
    conc_edges: np.ndarray         # concentration class edges
    freq: np.ndarray               # % per (sector, class), shape (n_angle, n_conc)
    angle_bin: float
    n_points: int
    pollutant: str = ""

    @property
    def labels(self):
        e = self.conc_edges
        lab = [f"{e[i]:g} – {e[i+1]:g}" for i in range(len(e) - 2)]
        return lab + [f"> {e[-2]:g}"]


def pollution_rose(dates, conc, wd, *, angle_bin=30, conc_bin=1, max_conc=30,
                   pollutant="", **filters) -> RoseResult:
    """Pollution rose (Run_PolRose / ZF_WMNewRosePlot): frequency (%) per sector and concentration class.

    The last class gathers all values ≥ max_conc (and, as in the WaveMetrics
    code, all values outside the histogram range).
    """
    conc = np.asarray(conc, dtype=float)
    wd = np.asarray(wd, dtype=float)
    m = data_mask(dates, conc, **filters) & np.isfinite(wd)
    c, w = conc[m], wd[m]
    n_ang = int(round(360 / angle_bin))
    n_conc = 1 + int(round(max_conc / conc_bin))
    half = angle_bin / 2
    freq = np.zeros((n_ang, n_conc))
    for i in range(n_ang):
        a0, a1 = i * angle_bin - half, i * angle_bin + half
        sel = ((w >= a0) & (w < a1)) | (((w - 360) >= a0) & ((w - 360) < a1))
        cs = c[sel]
        idx = np.floor(cs / conc_bin).astype(int)
        idx[(idx < 0) | (idx >= n_conc)] = n_conc - 1
        freq[i] = np.bincount(idx, minlength=n_conc)
    freq *= 100.0 / len(c)
    edges = np.arange(n_conc + 1) * float(conc_bin)
    return RoseResult(np.arange(n_ang) * float(angle_bin), edges, freq, angle_bin, len(c), pollutant)


# ---------------------------------------------------------------------------
# Openair (R)
# ---------------------------------------------------------------------------

def openair_polarplot(dates, conc, ws, wd, *, rscript="Rscript", resolution="fine",
                      statistic="mean", k=100, limits=20, percentile=0, ws_unit="km/h",
                      ws_min=0.0, workdir=None, **filters) -> pd.DataFrame:
    """Run polarPlot() from the R package "openair" (as Openair() in Igor).

    Requires R and the openair package. ``rscript``: path to Rscript(.exe).
    Returns a DataFrame with u, v, z, plus ws (radius) and wd (direction, degrees).
    """
    exe = shutil.which(rscript) or (rscript if os.path.exists(rscript) else None)
    if exe is None:
        raise FileNotFoundError(f"Rscript not found: {rscript}")
    d = prepare_wind_data(dates, conc, ws, wd, ws_unit=ws_unit, ws_min=ws_min, **filters)
    workdir = workdir or tempfile.mkdtemp(prefix="zefir_openair_")
    data_path = os.path.join(workdir, "data.txt").replace("\\", "/")
    out_path = os.path.join(workdir, "output.txt").replace("\\", "/")
    pd.DataFrame({"conc2use": d["conc"], "ws2use": d["ws"], "wd2use": d["wd"]}).to_csv(
        data_path, sep="\t", index=False)
    script = (
        "library('openair')\n"
        f"mydata <- read.table('{data_path}', header=TRUE, sep='\\t')\n"
        f"output <- polarPlot(mydata, percentile={percentile}, pollutant='conc2use', x='ws2use', "
        f"wd='wd2use', limits=c(0,{limits}), resolution='{resolution}', statistic='{statistic}', k={k})\n"
        f"write.table(output$data, '{out_path}', sep='\\t')\n"
    )
    script_path = os.path.join(workdir, "script.r")
    with open(script_path, "w") as f:
        f.write(script)
    res = subprocess.run([exe, script_path], capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError("openair computation failed:\n" + res.stderr)
    out = pd.read_csv(out_path, sep="\t")
    out = out.rename(columns={out.columns[0]: "u", out.columns[1]: "v", out.columns[2]: "z"})
    out["ws"] = np.hypot(out["u"], out["v"])
    out["wd"] = np.mod(np.degrees(np.arctan2(out["u"], out["v"])), 360)
    return out
