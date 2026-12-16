"""Data input: Igor text files (.itx), Igor dates, HYSPLIT trajectories (tdump)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

IGOR_EPOCH = pd.Timestamp("1904-01-01")


def igor_to_datetime(secs) -> pd.DatetimeIndex:
    """Convert Igor seconds (since 1904-01-01) to pandas datetimes."""
    secs = np.asarray(secs, dtype=float)
    return pd.DatetimeIndex(IGOR_EPOCH + pd.to_timedelta(secs, unit="s"))


def datetime_to_igor(dates) -> np.ndarray:
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    return ((dates - IGOR_EPOCH) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def read_itx(path: str, convert_dates: bool = True) -> dict[str, np.ndarray | pd.DatetimeIndex]:
    """Read an Igor Text file (.itx) and return {wave_name: values}.

    Handles several WAVES/BEGIN/END blocks and CR, LF or CRLF line endings.
    Waves whose data units are "dat" (SetScale d ... "dat") are converted to
    datetimes when ``convert_dates`` is true.
    """
    with open(path, "rb") as f:
        raw = f.read().decode("latin-1")
    lines = re.split(r"\r\n|\r|\n", raw)
    waves: dict[str, list] = {}
    order: list[str] = []
    date_waves: set[str] = set()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.upper().startswith("WAVES"):
            parts = line.split()
            names = parts[1:]
            text_wave = "/T" in parts[0].upper()
            i += 1
            while i < len(lines) and lines[i].strip().upper() != "BEGIN":
                i += 1
            i += 1
            rows = []
            while i < len(lines) and lines[i].strip().upper() != "END":
                s = lines[i].strip()
                if s:
                    rows.append(s.split("\t") if "\t" in s else s.split())
                i += 1
            for k, name in enumerate(names):
                col = [r[k] if k < len(r) else "" for r in rows]
                if not text_wave:
                    col = [float(v) if v not in ("", "NaN", "nan") else np.nan for v in col]
                waves[name] = col
                order.append(name)
        elif line.startswith("X "):
            for m in re.finditer(r'SetScale\s+(?:d|y)\s+[^,]+,[^,]+,\s*"dat"\s*,\s*([^;\s]+)', line):
                date_waves.add(m.group(1))
        i += 1
    out = {}
    for name in order:
        arr = np.asarray(waves[name], dtype=object if isinstance(waves[name][0] if waves[name] else 0, str) else float)
        if convert_dates and name in date_waves:
            out[name] = igor_to_datetime(arr)
        else:
            out[name] = arr
    return out


# ---------------------------------------------------------------------------
# HYSPLIT trajectories
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    """One HYSPLIT back-trajectory (tdump file).

    ``data`` holds one row per endpoint (hour), in file order (row 0 is the
    arrival at the receptor site), with columns: traj, year, month, day, hour,
    age, lat, lon, height, then the meteorological variables (PRESSURE,
    RAINFALL, MIXDEPTH, ...).
    """
    path: str
    data: pd.DataFrame
    met_vars: list[str] = field(default_factory=list)
    direction: str = "BACKWARD"

    @property
    def lat(self):
        return self.data["lat"].to_numpy()

    @property
    def lon(self):
        return self.data["lon"].to_numpy()

    @property
    def height(self):
        return self.data["height"].to_numpy()

    def __len__(self):
        return len(self.data)


def read_tdump(path: str, traj_index: int | None = 1) -> Trajectory:
    """Read a HYSPLIT output file (tdump format).

    ``traj_index``: number of the trajectory to keep when the file holds several
    (1 by default; None keeps all).
    """
    with open(path, "rb") as f:
        lines = [l for l in re.split(r"\r\n|\r|\n", f.read().decode("latin-1")) if l.strip()]
    ngrids = int(lines[0].split()[0])
    k = 1 + ngrids
    head = lines[k].split()
    ntraj = int(head[0])
    direction = head[1] if len(head) > 1 else "BACKWARD"
    k += 1 + ntraj
    var_line = lines[k].split()
    nvars = int(var_line[0])
    met_vars = var_line[1:1 + nvars]
    k += 1
    cols = ["traj", "grid", "year", "month", "day", "hour", "minute", "fhour", "age",
            "lat", "lon", "height"] + met_vars
    rows = [l.split() for l in lines[k:]]
    rows = [r[:len(cols)] for r in rows if len(r) >= 12]
    df = pd.DataFrame(np.asarray(rows, dtype=float), columns=cols[:len(rows[0])] if rows else cols)
    if traj_index is not None and len(df):
        df = df[df["traj"] == traj_index].reset_index(drop=True)
    df = df.drop(columns=["grid", "minute", "fhour"], errors="ignore")
    return Trajectory(path=path, data=df, met_vars=met_vars, direction=direction)


def traj_filename(date: pd.Timestamp, prefix: str, ext: str = "") -> str:
    """ZeFir file name: prefix + yymmddhh (+ extension). Same as aammddhh() in Igor."""
    return f"{prefix}{date:%y%m%d%H}{ext}"
