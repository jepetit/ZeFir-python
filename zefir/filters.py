"""Input data filtering: equivalent of DataFilter() in ZeFir for Igor."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def data_mask(dates, conc, *, conc_min=None, conc_max=None, season="all",
              start=None, end=None, ext=None, ext_min=None, ext_max=None,
              periods=None, years=None, months=None, seasons=None, weekdays=None,
              hours=None) -> np.ndarray:
    """Boolean mask of the points to keep.

    Same logic as DataFilter():
    - ``start``/``end``: time window (replaces MinIndex/MaxIndex);
    - ``conc_min``/``conc_max``: concentration thresholds (inclusive);
    - ``season``: "all", "DJF", "MAM", "JJA" or "SON";
    - ``ext``, ``ext_min``, ``ext_max``: filter on an external variable;
    - ``periods``: list of (start, end) periods to keep (e.g. drawn on a graph);
      a point is kept if it falls in at least one of them. None or [] = no restriction;
    - ``years``, ``months`` (1–12), ``seasons`` ("DJF"...), ``weekdays`` (0 = Monday … 6),
      ``hours`` (0–23): lists of allowed values (calendar filters). None = no restriction;
      an empty list keeps nothing. A point must match every given list.
    NaN concentrations are always excluded (NaNBool); when an external-variable limit
    is set, points without an external value (NaN) are excluded too.
    """
    dates = pd.DatetimeIndex(dates)
    conc = np.asarray(conc, dtype=float)
    if len(dates) != len(conc):
        raise ValueError("Concentration and dates have different lengths")
    m = np.isfinite(conc)
    if start is not None:
        m &= dates >= pd.Timestamp(start)
    if end is not None:
        m &= dates <= pd.Timestamp(end)
    with np.errstate(invalid="ignore"):
        if conc_min is not None:
            m &= ~(conc < conc_min)
        if conc_max is not None:
            m &= ~(conc > conc_max)
        if ext is not None:
            ext = np.asarray(ext, dtype=float)
            if len(ext) != len(conc):
                raise ValueError("The external variable has a different length")
            if ext_min is not None or ext_max is not None:
                m &= np.isfinite(ext)      # no external value = cannot pass the filter
            if ext_min is not None:
                m &= ~(ext < ext_min)
            if ext_max is not None:
                m &= ~(ext > ext_max)
    if periods:
        m &= in_periods(dates, periods)
    cal = (("years", years, dates.year), ("months", months, dates.month),
           ("weekdays", weekdays, dates.dayofweek), ("hours", hours, dates.hour))
    for _, allowed, values in cal:
        if allowed is not None:
            m &= np.isin(values, list(allowed))
    if seasons is not None:
        bad = [x for x in seasons if x not in SEASONS]
        if bad:
            raise ValueError(f"Unknown season: {bad[0]}")
        m &= np.isin(dates.month, [mo for x in seasons for mo in SEASONS[x]])
    if season and season != "all":
        if season not in SEASONS:
            raise ValueError(f"Unknown season: {season}")
        m &= np.isin(dates.month, SEASONS[season])
    return m


def in_periods(dates, periods) -> np.ndarray:
    """True for dates falling inside at least one (start, end) period (bounds inclusive)."""
    dates = pd.DatetimeIndex(dates)
    keep = np.zeros(len(dates), bool)
    for a, b in periods:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if b < a:
            a, b = b, a
        keep |= (dates >= a) & (dates <= b)
    return keep


def align_on_dates(src_dates, values, target_dates, tolerance=None) -> np.ndarray:
    """Put a variable measured at ``src_dates`` on ``target_dates`` (nearest time).

    Used when a variable comes from another file than the concentration (other
    time base or other length). ``tolerance``: maximum time difference
    (default: the median time step of ``src_dates``); beyond it the value is NaN.
    """
    src = pd.DatetimeIndex(src_dates)
    vals = np.asarray(values, dtype=float)
    ok = ~pd.isna(src)
    src, vals = src[ok], vals[ok]
    if len(src) == 0:
        return np.full(len(target_dates), np.nan)
    if tolerance is None:
        step = pd.Series(src.sort_values()).diff().median()
        tolerance = step if pd.notna(step) and step > pd.Timedelta(0) else pd.Timedelta("1h")
    left = pd.DataFrame({"t": pd.DatetimeIndex(target_dates), "i": np.arange(len(target_dates))})
    right = pd.DataFrame({"t": src, "v": vals}).sort_values("t").drop_duplicates("t")
    tmp = left.dropna(subset=["t"]).sort_values("t")
    merged = pd.merge_asof(tmp, right, on="t", direction="nearest", tolerance=pd.Timedelta(tolerance))
    out = np.full(len(target_dates), np.nan)
    out[merged["i"].to_numpy()] = merged["v"].to_numpy(dtype=float)
    return out
