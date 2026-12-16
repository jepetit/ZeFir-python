"""ZeFir plots (matplotlib; cartopy optional for map backgrounds)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

from .wind import WindResult, RoseResult
from .traj import TrajResult, Comparison

GREY = (55000 / 65535,) * 3


def zefir_cmap(name="Spectral_r"):
    """Default ZeFir colour map: reversed Spectral, zero values in grey (CustomCS)."""
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(GREY)
    cmap.set_under(GREY)
    return cmap


def _zero_masked(a):
    a = np.asarray(a, dtype=float)
    return np.ma.masked_where(~np.isfinite(a) | (a == 0), a)


# ---------------------------------------------------------------------------
# Wind
# ---------------------------------------------------------------------------

def plot_wind_polar(res: WindResult, which="conc", ax=None, cmap=None, vmin=None, vmax=None,
                    title=None, colorbar=True):
    """NWR/SWIM polar plot (0 = North, clockwise, radius = wind speed)."""
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 5.2))
    data = res.conc if which == "conc" else res.jp
    da = res.angle[1] - res.angle[0]
    ds = res.speed[1] - res.speed[0]
    th = np.deg2rad(np.append(res.angle, res.angle[-1] + da) - da / 2)
    r = np.append(res.speed, res.speed[-1] + ds) - ds / 2
    r[0] = 0
    mesh = ax.pcolormesh(th, r, _zero_masked(data).T, cmap=cmap or zefir_cmap(), vmin=vmin,
                         vmax=vmax, shading="flat")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontweight="bold")
    ax.set_ylim(0, r[-1])
    ax.set_rlabel_position(22.5)
    ax.grid(color="white", ls="--", lw=0.7)
    if colorbar:
        lab = (f"{res.pollutant} (estimated)" if which == "conc" else "joint probability")
        ax.figure.colorbar(mesh, ax=ax, pad=0.1, shrink=0.8, label=lab)
    ax.set_title(title or f"{res.method} – {'estimated concentration' if which == 'conc' else 'joint probability'}")
    return ax


def plot_wind_rect(res: WindResult, which="conc", ax=None, cmap=None, title=None):
    """Rectangular view (direction on x, wind speed on y)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    data = res.conc if which == "conc" else res.jp
    da = res.angle[1] - res.angle[0]
    ds = res.speed[1] - res.speed[0]
    m = ax.imshow(_zero_masked(data).T, origin="lower", aspect="auto", cmap=cmap or zefir_cmap(),
                  extent=(-da / 2, res.angle[-1] + da / 2, -ds / 2, res.speed[-1] + ds / 2))
    ax.set_xticks(np.arange(0, 360, 45))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontweight="bold")
    ax.set_ylabel("Wind speed (km/h)")
    ax.figure.colorbar(m, ax=ax, label=res.pollutant if which == "conc" else "joint probability")
    ax.set_title(title or res.method)
    return ax


def plot_rose(rose: RoseResult, ax=None, cmap="Spectral_r", title=None):
    """Pollution rose stacked by concentration class (in %)."""
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6.5, 5.5))
    n_conc = rose.freq.shape[1]
    cols = plt.get_cmap(cmap)(np.linspace(0, 1, n_conc))
    width = np.deg2rad(rose.angle_bin) * 0.9
    theta = np.deg2rad(rose.angle_centers)
    bottom = np.zeros(len(theta))
    for k in range(n_conc):
        ax.bar(theta, rose.freq[:, k], width=width, bottom=bottom, color=cols[k],
               edgecolor="0.13", lw=0.3, label=rose.labels[k])
        bottom += rose.freq[:, k]
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontweight="bold")
    ax.yaxis.set_major_formatter(lambda v, p: f"{v:g} %")
    ax.legend(loc="center left", bbox_to_anchor=(1.1, 0.5), fontsize=8, title=rose.pollutant)
    ax.set_title(title or "Pollution rose")
    return ax


def plot_openair(df: pd.DataFrame, ax=None, cmap=None, max_ws=None, title="Openair polarPlot"):
    """Polar plot from the output of openair_polarplot()."""
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 5.2))
    d = df.dropna(subset=["z"])
    if max_ws is not None:
        d = d[d["ws"] <= max_ws]
    sc = ax.scatter(np.deg2rad(d["wd"]), d["ws"], c=d["z"], s=6, marker="s", cmap=cmap or zefir_cmap())
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.figure.colorbar(sc, ax=ax, pad=0.1, shrink=0.8)
    ax.set_title(title)
    return ax


# ---------------------------------------------------------------------------
# Trajectory maps
# ---------------------------------------------------------------------------

def _has_cartopy():
    try:
        import cartopy  # noqa: F401
        return True
    except ImportError:
        return False


PROJECTIONS = [
    "Equirectangular",
    "Mercator",
    "Lambert conformal conic",
    "Albers equal-area conic",
    "Azimuthal equidistant (site)",
    "Lambert azimuthal equal-area (site)",
    "Stereographic (site)",
    "Orthographic (site)",
    "Robinson",
    "Mollweide",
]


def make_projection(name="Equirectangular", extent=None, center=None):
    """cartopy projection from its ZeFir name.

    ``extent`` = (lon_min, lon_max, lat_min, lat_max) sets the central longitude and, for
    conic projections, the standard parallels; ``center`` = (lat, lon) is the centre of the
    azimuthal projections (the receptor site), the middle of ``extent`` by default.
    """
    import cartopy.crs as ccrs
    if extent is None:
        extent = (-180, 180, -90, 90)
    lon0, lon1, lat0, lat1 = extent
    clon = (lon0 + lon1) / 2
    clat = (lat0 + lat1) / 2
    if center is not None:
        clat, clon = center
    if clon > 180:
        clon -= 360
    dlat = lat1 - lat0
    par = (lat0 + dlat / 6, lat1 - dlat / 6)
    if name == "Equirectangular":
        return ccrs.PlateCarree(central_longitude=0 if lon1 <= 180 else 180)
    if name == "Mercator":
        return ccrs.Mercator(central_longitude=clon)
    if name == "Lambert conformal conic":
        return ccrs.LambertConformal(central_longitude=clon, central_latitude=(lat0 + lat1) / 2,
                                     standard_parallels=par)
    if name == "Albers equal-area conic":
        return ccrs.AlbersEqualArea(central_longitude=clon, central_latitude=(lat0 + lat1) / 2,
                                    standard_parallels=par)
    if name.startswith("Azimuthal equidistant"):
        return ccrs.AzimuthalEquidistant(central_longitude=clon, central_latitude=clat)
    if name.startswith("Lambert azimuthal"):
        return ccrs.LambertAzimuthalEqualArea(central_longitude=clon, central_latitude=clat)
    if name.startswith("Stereographic"):
        return ccrs.Stereographic(central_longitude=clon, central_latitude=clat)
    if name.startswith("Orthographic"):
        return ccrs.Orthographic(central_longitude=clon, central_latitude=clat)
    if name == "Robinson":
        return ccrs.Robinson(central_longitude=clon)
    if name == "Mollweide":
        return ccrs.Mollweide(central_longitude=clon)
    raise ValueError(f"Unknown projection: {name}")


def projected_aspect(extent, projection="Equirectangular", center=None):
    """Height / width of the zone once projected (used to size map figures)."""
    if not _has_cartopy() or projection == "Equirectangular":
        return (extent[3] - extent[2]) / max(extent[1] - extent[0], 1e-6)
    import cartopy.crs as ccrs
    proj = make_projection(projection, extent, center)
    lon = np.r_[np.linspace(extent[0], extent[1], 25), np.full(25, extent[1]),
                np.linspace(extent[1], extent[0], 25), np.full(25, extent[0])]
    lat = np.r_[np.full(25, extent[2]), np.linspace(extent[2], extent[3], 25),
                np.full(25, extent[3]), np.linspace(extent[3], extent[2], 25)]
    if projection == "Mercator":
        lat = np.clip(lat, -84, 84)
    xy = proj.transform_points(ccrs.PlateCarree(), lon, lat)[:, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 3:
        return (extent[3] - extent[2]) / max(extent[1] - extent[0], 1e-6)
    w, h = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
    return h / max(w, 1e-9)


def add_outlines(ax, extent=None, style=None):
    """Draw the map background (coastlines, borders…) – see :mod:`zefir.basemaps`."""
    from . import basemaps
    return basemaps.draw_background(ax, extent, style)


def new_map_axes(fig, extent, coastlines=True, subplot=111, projection="Equirectangular", center=None,
                 style=None):
    """Create map axes in ``fig``.

    With cartopy: any projection of :data:`PROJECTIONS` (data stay in lon/lat).
    Without cartopy: plain lon/lat axes (equirectangular only).
    ``coastlines``: draw the map background; ``style``: a :class:`zefir.basemaps.MapStyle`
    (default: :func:`zefir.basemaps.get_default_style`).
    """
    if _has_cartopy():
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        sp = subplot if isinstance(subplot, tuple) else (subplot,)
        ax = fig.add_subplot(*sp, projection=make_projection(projection, extent, center))
        ext = list(extent)
        if projection == "Mercator":
            ext[2], ext[3] = max(ext[2], -84), min(ext[3], 84)
        try:
            ax.set_extent(ext, crs=ccrs.PlateCarree())
        except Exception:
            ax.set_global()
        if coastlines:
            add_outlines(ax, ext, style)
        try:
            gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, lw=0.3, color="0.5", alpha=0.5,
                              x_inline=False, y_inline=False)
            gl.top_labels = gl.right_labels = False
            ax.zefir_gridliner = gl
        except Exception:
            ax.gridlines(crs=ccrs.PlateCarree(), lw=0.3, color="0.5", alpha=0.5)
        ax.zefir_projection = projection
        return ax
    if projection != "Equirectangular":
        import warnings
        warnings.warn("Map projections need cartopy: equirectangular map drawn instead.")
    ax = fig.add_subplot(*(subplot if isinstance(subplot, tuple) else (subplot,)))
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect("equal")
    if coastlines:
        add_outlines(ax, extent, style)
    ax.grid(color="0.85", lw=0.4)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    return ax


def axes_to_lonlat(ax, x0, x1, y0, y1):
    """Convert a rectangle drawn on map axes (projection coordinates) into a lon/lat box."""
    if not hasattr(ax, "projection"):
        return x0, x1, y0, y1
    import cartopy.crs as ccrs
    t = np.linspace(0, 1, 15)
    xs = np.r_[x0 + (x1 - x0) * t, np.full(15, x1), x1 - (x1 - x0) * t, np.full(15, x0)]
    ys = np.r_[np.full(15, y0), y0 + (y1 - y0) * t, np.full(15, y1), y1 - (y1 - y0) * t]
    ll = ccrs.PlateCarree().transform_points(ax.projection, xs, ys)[:, :2]
    ll = ll[np.isfinite(ll).all(axis=1)]
    if not len(ll):
        raise ValueError("The rectangle is outside the map")
    return ll[:, 0].min(), ll[:, 0].max(), ll[:, 1].min(), ll[:, 1].max()


def _map_axes(extent, ax=None, coastlines=True, figsize=(8, 6), projection="Equirectangular", center=None):
    """Return (axes, is_cartopy). Creates a pyplot figure if ``ax`` is not given."""
    if ax is None:
        ax = new_map_axes(plt.figure(figsize=figsize), extent, coastlines, projection=projection,
                          center=center)
    return ax, hasattr(ax, "projection")


def _cbar_kw(extent, ax=None):
    """Horizontal colour bar under wide maps, vertical otherwise."""
    if ax is not None and hasattr(ax, "projection"):
        x0, x1, y0, y1 = ax.get_extent()
        wide = (x1 - x0) > 1.3 * (y1 - y0)
    else:
        wide = (extent[1] - extent[0]) > 1.3 * (extent[3] - extent[2])
    if wide:
        geo = ax is not None and hasattr(ax, "projection")
        return dict(orientation="horizontal", shrink=0.7, pad=0.08 if geo else 0.16, aspect=35)
    return dict(orientation="vertical", shrink=0.8)


def plot_traj_map(res: TrajResult, which="result", ax=None, cmap=None, vmin=None, vmax=None,
                  coastlines=True, title=None, label=None, projection="Equirectangular"):
    """PSCF/CWT/CF map (``which="result"``) or trajectory density (``which="density"``).

    ``projection``: one of :data:`PROJECTIONS` (used when ``ax`` is not given; needs cartopy).
    """
    data = res.result if which == "result" else res.traj_density
    site = res.site[0] if isinstance(res.site, list) else res.site
    ax, geo = _map_axes(res.extent, ax, coastlines, projection=projection, center=site)
    kw = {}
    if geo:
        import cartopy.crs as ccrs
        kw["transform"] = ccrs.PlateCarree()
    lon_e = np.append(res.lon, res.lon[-1] + res.cell_size)
    lat_e = np.append(res.lat, res.lat[-1] + res.cell_size)
    cm = (cmap if not isinstance(cmap, str) else plt.get_cmap(cmap)) if cmap else zefir_cmap()
    cm = cm.copy()
    cm.set_bad((0, 0, 0, 0))   # empty cells are transparent so the map background stays visible
    mesh = ax.pcolormesh(lon_e, lat_e, _zero_masked(data).T, cmap=cm,
                         vmin=vmin, vmax=vmax, alpha=0.9, **kw)
    sites = res.site if isinstance(res.site, list) else [res.site]
    for s in sites:
        if s is not None:
            ax.plot(s[1], s[0], "o", mfc="0.2", mec="white", ms=7, **kw)
    lab = label or ("log10(n+1)" if which == "density" else
                    {"PSCF": "probability", "CWT": "concentration", "CF": "concentration"}.get(res.method, "conc. / prob."))
    ax.figure.colorbar(mesh, ax=ax, label=lab, **_cbar_kw(res.extent, ax))
    ax.set_title(title or (f"{res.method} {res.pollutant}" if which == "result" else "Trajectory density"))
    return ax


def plot_comparison(cmp: Comparison, ax=None, coastlines=True, projection="Equirectangular"):
    """Map of the difference between two results (CompareMaps)."""
    extent = (cmp.lon[0], cmp.lon[-1] + cmp.cell_size, cmp.lat[0], cmp.lat[-1] + cmp.cell_size)
    ax, geo = _map_axes(extent, ax, coastlines, projection=projection)
    kw = {}
    if geo:
        import cartopy.crs as ccrs
        kw["transform"] = ccrs.PlateCarree()
    lim = np.nanmax(np.abs(cmp.difference)) or 1
    lon_e = np.append(cmp.lon, cmp.lon[-1] + cmp.cell_size)
    lat_e = np.append(cmp.lat, cmp.lat[-1] + cmp.cell_size)
    mesh = ax.pcolormesh(lon_e, lat_e, cmp.difference.T, cmap="RdBu_r",
                         norm=mcolors.TwoSlopeNorm(0, -lim, lim), **kw)
    ax.figure.colorbar(mesh, ax=ax, label="difference", **_cbar_kw(extent, ax))
    ax.set_title(f"Spearman = {cmp.spearman:.3f}   Pearson = {cmp.pearson:.3f}")
    return ax


def plot_trajectories(trajs, color_by="date", values=None, dates=None, extent=None, ax=None,
                      cmap="viridis", coastlines=True, lw=0.6, projection="Equirectangular"):
    """Plot trajectories coloured by date, height or concentration (Explore Traj).

    ``color_by``: "date", "height" or "conc" (``values`` = concentrations, one per trajectory).
    """
    from matplotlib.collections import LineCollection
    trajs = [t for t in trajs if t is not None]
    if extent is None:
        lons = np.concatenate([t.lon for t in trajs])
        lats = np.concatenate([t.lat for t in trajs])
        extent = (lons.min() - 2, lons.max() + 2, lats.min() - 2, lats.max() + 2)
    ax, geo = _map_axes(extent, ax, coastlines, projection=projection,
                        center=(trajs[0].lat[0], trajs[0].lon[0]))
    kw = {}
    if geo:
        import cartopy.crs as ccrs
        kw["transform"] = ccrs.PlateCarree()
    cm = plt.get_cmap(cmap)
    if color_by == "height":
        segs, cvals = [], []
        for t in trajs:
            p = np.column_stack([t.lon, t.lat])
            segs += list(np.stack([p[:-1], p[1:]], axis=1))
            cvals += list(t.height[:-1])
        lc = LineCollection(segs, array=np.asarray(cvals), cmap=cm, lw=lw, **kw)
        ax.add_collection(lc)
        ax.figure.colorbar(lc, ax=ax, label="height (m)", **_cbar_kw(extent, ax))
    else:
        if color_by == "date":
            v = np.arange(len(trajs)) if dates is None else pd.DatetimeIndex(dates).asi8.astype(float)
            label = "date"
        else:
            v = np.asarray(values, dtype=float)
            label = "concentration"
        norm = mcolors.Normalize(np.nanmin(v), np.nanmax(v))
        order = np.argsort(v)
        for i in order:
            ax.plot(trajs[i].lon, trajs[i].lat, color=cm(norm(v[i])), lw=lw, **kw)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
        ckw = _cbar_kw(extent, ax)
        cb = ax.figure.colorbar(sm, ax=ax, label=label, **ckw)
        if color_by == "date" and dates is not None:
            (cb.ax.set_xticklabels if ckw["orientation"] == "horizontal" else cb.ax.set_yticklabels)([pd.Timestamp(int(x)).strftime("%d/%m") for x in cb.get_ticks()])
    ax.plot(trajs[0].lon[0], trajs[0].lat[0], "o", mfc="k", mec="white", ms=7, **kw)
    return ax


def plot_weighting(weighting, ax=None, log_n=None, title=None):
    """Weighting function W of the relative trajectory density log10(n+1) / max (x from 0 to 1).

    ``weighting``: :class:`zefir.traj.Weighting` (None = no weighting, W = 1).
    ``log_n``: optional log10(n+1) map (e.g. ``result.traj_density``) whose cells are shown as a
    histogram, to see how many cells receive each weight.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    x = np.linspace(0, 1, 801)
    w = np.ones_like(x) if weighting is None else weighting(x if x.max() > 0 else x + 1)
    if log_n is not None:
        v = np.asarray(log_n, dtype=float)
        v = v[np.isfinite(v) & (v > 0)]
        if v.size:
            ax2 = ax.twinx()
            ax2.hist(v / v.max(), bins=40, range=(0, 1), color="0.82", edgecolor="white", zorder=0)
            ax2.set_ylabel("cells", color="0.5", fontsize=8)
            ax2.tick_params(labelsize=7, colors="0.5")
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
    ax.plot(x, w, color="#c0392b", lw=2, drawstyle="default")
    if weighting is not None and weighting.kind == "discrete":
        for lim in weighting.limits:
            ax.axvline(lim, color="#c0392b", lw=0.6, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(min(0, np.nanmin(w)) - 0.05, max(1, np.nanmax(w)) + 0.05)
    ax.set_xlabel("log10(n+1) / max", fontsize=8)
    ax.set_ylabel("weight W", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(color="0.92")
    kind = "none" if weighting is None else weighting.kind
    ax.set_title(title or f"Weighting function ({kind})", fontsize=9)
    return ax


def plot_traj_stats(res: TrajResult, fig=None):
    """Summary of cut-off criteria and missing trajectories (TrajStat graph)."""
    f = res.flags
    n_exist = (~f["missing"]).sum()
    if fig is None:
        fig = plt.figure(figsize=(8, 5))
    axes = fig.subplots(4, 1, sharex=True)
    items = [("altitude", "Altitude criterion", (0.8, 0.53, 0)),
             ("rain", "Rain criterion", (0, 0.8, 0.8)),
             ("pbl", "Arrival height > PBL", (0.4, 0.8, 0)),
             ("missing", "Missing trajectories", (1, 0, 0))]
    for ax, (col, lab, c) in zip(axes, items):
        ax.vlines(f.index[f[col]], 0, 1, color=c, lw=1)
        pct = 100 * f[col].sum() / (len(f) if col == "missing" else max(n_exist, 1))
        ax.set_yticks([])
        ax.set_ylabel(f"{lab}\n{pct:.1f} %", rotation=0, ha="right", va="center", fontsize=8, color=c)
    fig.subplots_adjust(left=0.3, hspace=0.3)
    return fig


# ---------------------------------------------------------------------------
# Cluster analysis
# ---------------------------------------------------------------------------

def cluster_colors(n):
    """Distinct colours for clusters 1..n (index 0 = grey for "not clustered")."""
    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    return [(0.6, 0.6, 0.6)] + [cmap(i % cmap.N) for i in range(n)]


def plot_cluster_tsv(res, ax=None, max_n=30):
    """Increase of the total spatial variance (TSV, %) when going from N to N−1 clusters, vs N
    (HYSPLIT's DELPCT plot). A large value means N clusters should not be merged further:
    the suggested numbers of clusters are marked; the dashed line is the chosen number."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    t = res.tsv.dropna(subset=["pct_change"]).set_index("n_clusters")["pct_change"]
    n = np.array([k for k in t.index + 1 if 2 <= k <= max_n])
    y = np.array([t[k - 1] for k in n])
    ax.plot(n, y, "o-", color="0.15", ms=4, lw=1)
    for k in res.suggested[:4]:
        if k in n:
            ax.annotate(f"{k}", (k, t[k - 1]), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=9, color="#c0392b", fontweight="bold")
            ax.plot(k, t[k - 1], "o", color="#c0392b", ms=6)
    ax.axvline(res.n_clusters, color="#2e86c1", lw=0.9, ls="--", label=f"chosen: {res.n_clusters}")
    ax.set_xlabel("number of clusters N")
    ax.set_ylabel("TSV increase from N to N−1 (%)")
    if len(n):
        ax.set_xlim(1.5, n.max() + 0.5)
    ax.grid(color="0.9")
    ax.legend(fontsize=8)
    sugg = ", ".join(str(k) for k in res.suggested[:4]) or "none"
    ax.set_title(f"{res.method} – total spatial variance (suggested: {sugg})", fontsize=10)
    return ax


def plot_cluster_means(res, ax=None, show_members=False, projection="Equirectangular", coastlines=True,
                       title=None):
    """Mean trajectory of each cluster on a map (% of trajectories in the legend);
    ``show_members`` also draws every trajectory in the colour of its cluster."""
    lats = [m["lat"].to_numpy() for m in res.means.values()]
    lons = [m["lon"].to_numpy() for m in res.means.values()]
    if show_members and res.trajectories:
        for t in res.trajectories:
            if t is not None:
                lats.append(t.lat)
                lons.append(t.lon)
    la, lo = np.concatenate(lats), np.concatenate(lons)
    extent = (lo.min() - 3, lo.max() + 3, max(la.min() - 3, -90), min(la.max() + 3, 90))
    ax, geo = _map_axes(extent, ax, coastlines, projection=projection, center=res.site)
    kw = {}
    if geo:
        import cartopy.crs as ccrs
        kw["transform"] = ccrs.PlateCarree()
    cols = cluster_colors(res.n_clusters)
    if show_members and res.trajectories:
        for t, k in zip(res.trajectories, res.labels):
            if t is not None and k > 0:
                ax.plot(t.lon, t.lat, color=cols[k], lw=0.3, alpha=0.35, **kw)
    pct = res.percentages
    for k, m in sorted(res.means.items()):
        ax.plot(m["lon"], m["lat"], color=cols[k], lw=2.6, label=f"C{k} ({pct.get(k, 0):.0f} %)", **kw)
        every = m.iloc[::12]
        ax.plot(every["lon"], every["lat"], "o", color=cols[k], ms=3.5, mec="white", mew=0.5, **kw)
    if res.site:
        ax.plot(res.site[1], res.site[0], "o", mfc="k", mec="white", ms=7, **kw)
    ax.legend(loc="best", fontsize=8, framealpha=0.85)
    ax.set_title(title or f"{res.method} – {res.n_clusters} clusters (dots every 12 h)")
    return ax


def plot_cluster_timeseries(res, fig=None):
    """Concentration time series with the cluster of each date as a colour band (as in Igor)."""
    if fig is None:
        fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1], sharex=ax)
    cols = cluster_colors(res.n_clusters)
    d = pd.DatetimeIndex(res.dates)
    if res.conc is not None:
        ax.plot(d, res.conc, color="0.15", lw=0.8)
        ax.set_ylabel(res.pollutant or "concentration")
    ax.grid(color="0.92")
    for k in range(1, res.n_clusters + 1):
        m = res.labels == k
        axb.vlines(d[m], 0, 1, color=cols[k], lw=2, label=f"C{k}")
    axb.set_yticks([])
    axb.set_ylim(0, 1)
    axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=min(res.n_clusters, 10), fontsize=8,
               frameon=False)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_title(f"{res.method} – concentration and cluster of each trajectory")
    return fig


def plot_cluster_conc(res, ax=None):
    """Concentration per cluster: whiskers 10–90 %, box 25–75 %, median, mean (as in Igor)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    st = res.conc_stats()
    st = st[st.index > 0]
    cols = cluster_colors(res.n_clusters)
    stats = [dict(med=r["p50"], q1=r["p25"], q3=r["p75"], whislo=r["p10"], whishi=r["p90"], mean=r["mean"],
                  fliers=[], label=f"C{k}\n(n={int(r['n'])})") for k, r in st.iterrows()]
    if stats:
        b = ax.bxp(stats, showmeans=True, showfliers=False, patch_artist=True,
                   medianprops=dict(color="black"),
                   meanprops=dict(marker="D", markerfacecolor="#990000", markeredgecolor="white", markersize=6))
        for patch, k in zip(b["boxes"], st.index):
            patch.set_facecolor(cols[k])
            patch.set_alpha(0.6)
    ax.set_ylabel(res.pollutant or "concentration")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="0.9")
    ax.set_title("Concentration per cluster (◆ mean)")
    return ax


def plot_cluster_frequency(res, ax=None):
    """Monthly share (%) of each cluster."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    d = pd.DatetimeIndex(res.dates)
    df = pd.DataFrame({"month": d.month, "cluster": res.labels})
    df = df[df["cluster"] > 0]
    tab = pd.crosstab(df["month"], df["cluster"], normalize="index") * 100
    cols = cluster_colors(res.n_clusters)
    bottom = np.zeros(len(tab))
    x = np.arange(len(tab))
    for k in tab.columns:
        ax.bar(x, tab[k], bottom=bottom, color=cols[k], label=f"C{k}", width=0.8)
        bottom += tab[k].to_numpy()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(x)
    ax.set_xticklabels([months[m - 1] for m in tab.index])
    ax.set_ylabel("% of trajectories")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, ncol=min(len(tab.columns), 6), loc="upper center", bbox_to_anchor=(0.5, -0.1),
              frameon=False)
    ax.set_title("Cluster frequency per month")
    return ax


def plot_confusion(confusion: pd.DataFrame, ax=None, accuracy=None):
    """Confusion matrix of a trained model (rows: known cluster, columns: predicted)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4.5))
    cm = confusion.to_numpy()
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.6 else "black")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_xticklabels(confusion.columns)
    ax.set_yticks(range(cm.shape[0]))
    ax.set_yticklabels(confusion.index)
    ax.set_xlabel("predicted cluster")
    ax.set_ylabel("known cluster")
    ax.figure.colorbar(im, ax=ax, shrink=0.8, label="share of the known cluster")
    ax.set_title("Cross-validation" + (f" – accuracy {100 * accuracy:.1f} %" if accuracy is not None else ""))
    return ax


def plot_cluster_density(res, fig=None, cell=1.0, mode="endpoints", hours=None, log=True, cmap=None,
                         show_mean=True, map_axes=None, projection="Equirectangular", coastlines=True,
                         extent=None):
    """Back-trajectory density of each cluster: one map per cluster, same colour scale.

    ``mode``: "endpoints" (% of the endpoints of the cluster, i.e. residence time) or
    "trajectories" (% of the trajectories of the cluster crossing the cell).
    ``map_axes(fig, extent, subplot)``: optional function creating the map axes (GUI).
    ``extent``: (lon_min, lon_max, lat_min, lat_max); None = fitted to the trajectories.
    """
    from .cluster import cluster_density
    lon_e, lat_e, dens = cluster_density(res, cell, mode, hours, extent)
    if fig is None:
        fig = plt.figure(figsize=(11, 8))
    extent = (lon_e[0], lon_e[-1], lat_e[0], lat_e[-1])
    n = len(dens)
    aspect = 1.0 / max(projected_aspect(extent, projection, res.site), 0.05)   # width / height of a panel
    ncol = min(range(1, n + 1), key=lambda c: abs(np.log(c * aspect / np.ceil(n / c) / 1.2)))
    nrow = int(np.ceil(n / ncol))
    hi = max(float(d.max()) for d in dens.values()) or 1.0
    pos = np.concatenate([d[d > 0] for d in dens.values()])
    if log:
        lo = max(float(pos.min()) if pos.size else hi / 1000, hi / 1e4)
        norm = mcolors.LogNorm(lo, hi)
    else:
        norm = mcolors.Normalize(0, hi)
    cm = (plt.get_cmap(cmap) if isinstance(cmap, str) else cmap) if cmap else zefir_cmap()
    cm = cm.copy()
    cm.set_bad((0, 0, 0, 0))
    cm.set_under((0, 0, 0, 0))
    cols = cluster_colors(res.n_clusters)
    pct = res.percentages
    axes, mesh = [], None
    for i, (k, d) in enumerate(dens.items()):
        sp = (nrow, ncol, i + 1)
        if map_axes is not None:
            ax = map_axes(fig, extent, sp)
        else:
            ax = new_map_axes(fig, extent, coastlines, subplot=sp, projection=projection, center=res.site)
        kw = {}
        if hasattr(ax, "projection"):
            import cartopy.crs as ccrs
            kw["transform"] = ccrs.PlateCarree()
        mesh = ax.pcolormesh(lon_e, lat_e, np.ma.masked_less_equal(d, 0).T, cmap=cm, norm=norm, alpha=0.9, **kw)
        if show_mean and k in res.means:
            m = res.means[k]
            ax.plot(m["lon"], m["lat"], color="white", lw=3.2, **kw)
            ax.plot(m["lon"], m["lat"], color=cols[k], lw=1.8, **kw)
        if res.site:
            ax.plot(res.site[1], res.site[0], "o", mfc="k", mec="white", ms=6, **kw)
        ax.set_title(f"C{k} – {pct.get(k, 0):.0f} % ({int(res.counts.get(k, 0))} traj.)",
                     color=cols[k], fontsize=9, fontweight="bold")
        gl = getattr(ax, "zefir_gridliner", None)          # smaller tick labels on small panels
        if gl is not None:
            gl.xlabel_style = {"size": 7}
            gl.ylabel_style = {"size": 7}
        if not hasattr(ax, "projection"):
            ax.tick_params(labelsize=7)
            ax.set_xlabel("")
            ax.set_ylabel("")
        axes.append(ax)
    lab = "% of the endpoints of the cluster" if mode == "endpoints" else "% of the trajectories of the cluster"
    if hours:
        lab += f" (first {hours:g} h)"
    cb = fig.colorbar(mesh, ax=axes, label=lab, orientation="horizontal", shrink=0.6, aspect=40, pad=0.06)
    for ax in axes:                      # every panel follows the colour controls of the GUI
        for art in ax.collections:
            if art.get_array() is not None and art.norm is norm:
                art.colorbar = cb
    fig.zefir_shared_scale = True
    fig.suptitle(f"{res.method} – back-trajectory density per cluster ({cell:g}° cells)", fontsize=11)
    return axes
