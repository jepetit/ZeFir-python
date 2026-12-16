"""Time-series exploration (ExploreVar): monthly, weekly, seasonal and diurnal box plots.

Each box shows the 10th, 25th, 50th, 75th and 90th percentiles and the mean,
the same statistics as ZeFir for Igor:
whiskers = 10th–90th percentiles, box = 25th–75th, line = median, diamond = mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

PERCENTILES = (10, 25, 50, 75, 90)
SEASONS = ("DJF", "MAM", "JJA", "SON")
SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SEASON_COLORS = {"DJF": "#4C78A8", "MAM": "#54A24B", "JJA": "#E45756", "SON": "#F58518"}


def _stats(s: pd.Series, key) -> pd.DataFrame:
    g = s.groupby(key)
    out = pd.DataFrame({f"p{p}": g.quantile(p / 100) for p in PERCENTILES})
    out["mean"] = g.mean()
    out["n"] = g.count()
    return out


def profiles(dates, values) -> dict[str, pd.DataFrame]:
    """Return the profiles 'monthly', 'weekly', 'seasonal', 'diurnal' and 'diurnal_DJF'…'diurnal_SON'.

    Each profile is a DataFrame with columns p10, p25, p50, p75, p90, mean and n.
    """
    s = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(dates)).dropna()
    idx = s.index
    season = pd.Index(idx.month.map(SEASON_OF_MONTH))
    out = {
        "monthly": _stats(s, idx.month),
        "weekly": _stats(s, idx.dayofweek),          # 0 = Monday
        "seasonal": _stats(s, season).reindex(list(SEASONS)).dropna(how="all"),
        "diurnal": _stats(s, idx.hour),
    }
    for sea in SEASONS:
        sub = s[season == sea]
        if len(sub):
            out[f"diurnal_{sea}"] = _stats(sub, sub.index.hour)
    return out


def plot_box_profile(df: pd.DataFrame, ax=None, title="", xlabels=None, color="#4C78A8",
                     ylabel=None, label_every=1):
    """Box plot of a profile (output of :func:`profiles`).

    Whiskers = p10–p90, box = p25–p75, line = median, diamond = mean (no outliers drawn).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3.5))
    df = df.dropna(subset=["p50"])
    stats = [dict(med=r["p50"], q1=r["p25"], q3=r["p75"], whislo=r["p10"], whishi=r["p90"],
                  mean=r["mean"], fliers=[], label=str(k)) for k, r in df.iterrows()]
    if not stats:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="0.5")
        ax.set_title(title)
        return ax
    pos = np.arange(len(stats))
    ax.bxp(stats, positions=pos, widths=0.6, showmeans=True, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor=color, alpha=0.45, edgecolor=color),
           medianprops=dict(color="black", lw=1.5),
           whiskerprops=dict(color=color), capprops=dict(color=color),
           meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=4))
    labels = list(xlabels) if xlabels is not None else [s["label"] for s in stats]
    ax.set_xticks(pos)
    ax.set_xticklabels([lab if i % label_every == 0 else "" for i, lab in enumerate(labels)])
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    return ax


def plot_overview(dates, values, name="", fig=None, same_y=False):
    """Exploration panel: time series + box plots (equivalent of the ExploreVar window).

    Rows: time series; diurnal and seasonal; weekly and monthly; diurnal for each season.
    ``same_y``: give all box plots the same automatic Y scale (see :func:`set_same_y`).
    """
    dates = pd.DatetimeIndex(dates)
    values = np.asarray(values, dtype=float)
    p = profiles(dates, values)
    if fig is None:
        fig = plt.figure(figsize=(12, 11))
    fig.set_layout_engine("constrained")
    gs = fig.add_gridspec(4, 12, height_ratios=[1, 1.1, 1.1, 1.1])

    ax = fig.add_subplot(gs[0, :])
    ax.plot(dates, values, lw=0.6, color="#4C78A8")
    ax.set_title(f"{name} – time series", fontsize=9)
    ax.set_ylabel(name, fontsize=9)
    loc = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.tick_params(labelsize=8)
    ax.grid(color="0.9")

    box_axes = [
        plot_box_profile(p["diurnal"], fig.add_subplot(gs[1, :8]), "Diurnal profile (hour)",
                         xlabels=[str(h) if h % 3 == 0 else "" for h in p["diurnal"].index], ylabel=name),
        plot_box_profile(p["seasonal"], fig.add_subplot(gs[1, 8:]), "Seasons"),
        plot_box_profile(p["weekly"], fig.add_subplot(gs[2, :5]), "Day of week",
                         xlabels=[WEEKDAYS[i] for i in p["weekly"].index], ylabel=name),
        plot_box_profile(p["monthly"], fig.add_subplot(gs[2, 5:]), "Month",
                         xlabels=[MONTHS[i - 1] for i in p["monthly"].index]),
    ]

    present = [s for s in SEASONS if f"diurnal_{s}" in p]
    width = 12 // max(len(present), 1)
    for k, sea in enumerate(present):
        a = fig.add_subplot(gs[3, k * width:(k + 1) * width])
        box_axes.append(a)
        d = p[f"diurnal_{sea}"]
        step = 6 if len(present) > 2 else 3
        plot_box_profile(d, a, f"Diurnal profile – {sea}",
                         xlabels=[str(h) if h % step == 0 else "" for h in d.index], color=SEASON_COLORS[sea],
                         ylabel=name if k == 0 else None)
    fig.suptitle("Whiskers: 10th–90th percentiles · box: 25th–75th · line: median · ◇: mean",
                 x=0.99, ha="right", fontsize=8, color="0.4")
    # remember each panel's own automatic scale, so the common scale can be switched on and off
    fig.zefir_box_axes = box_axes
    fig.zefir_own_ylim = [a.get_ylim() for a in box_axes]
    set_same_y(fig, same_y)
    return fig


def set_same_y(fig, same: bool):
    """Switch the box plots of :func:`plot_overview` between their own automatic Y scales
    and one common automatic Y scale (covering all panels)."""
    axes = getattr(fig, "zefir_box_axes", [])
    own = getattr(fig, "zefir_own_ylim", [])
    if not axes:
        return
    if same:
        lo = min(l[0] for l in own)
        hi = max(l[1] for l in own)
        for a in axes:
            a.set_ylim(lo, hi)
    else:
        for a, lim in zip(axes, own):
            a.set_ylim(*lim)
    fig.zefir_same_y = bool(same)
