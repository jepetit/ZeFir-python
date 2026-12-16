"""Map backgrounds: coastlines, country borders (several points of view), states/provinces,
official Chinese boundaries (cnmaps) and user files (shapefile / GeoJSON).

All layers are drawn as lines in longitude/latitude, on cartopy axes (any projection) or on
plain matplotlib axes. Layers that need a download fall back to the outlines shipped with
ZeFir when they cannot be obtained, and say so through ``warnings``.

Usage::

    from zefir import basemaps
    style = basemaps.MapStyle(borders="pov:chn", states=True, china=True,
                              extra_files=["my_regions.shp"])
    basemaps.set_default_style(style)          # used by every new map
"""
from __future__ import annotations

import json
import os
import warnings
import zipfile
from dataclasses import dataclass, field

import numpy as np

# Natural Earth "point of view" variants of admin-0 countries (10m only).
POV_COUNTRIES = {
    "arg": "Argentina", "bdg": "Bangladesh", "bra": "Brazil", "chn": "China", "deu": "Germany",
    "egy": "Egypt", "esp": "Spain", "fra": "France", "gbr": "United Kingdom", "grc": "Greece",
    "idn": "Indonesia", "ind": "India", "isr": "Israel", "ita": "Italy", "jpn": "Japan",
    "kor": "South Korea", "mar": "Morocco", "nep": "Nepal", "nld": "Netherlands", "pak": "Pakistan",
    "pol": "Poland", "prt": "Portugal", "pse": "Palestine", "rus": "Russia", "sau": "Saudi Arabia",
    "swe": "Sweden", "tur": "Turkey", "twn": "Taiwan", "ukr": "Ukraine", "usa": "United States",
    "vnm": "Vietnam",
}


def border_choices() -> list[tuple[str, str]]:
    """(code, label) of the available country-border sources."""
    out = [("naturalearth", "Natural Earth (de facto borders)")]
    out += [(f"pov:{c}", f"Natural Earth – {n} point of view") for c, n in
            sorted(POV_COUNTRIES.items(), key=lambda kv: kv[1])]
    out += [("builtin", "Built-in (offline, low resolution)"), ("none", "None")]
    return out


@dataclass
class MapStyle:
    """What to draw under the results.

    - ``borders``: "naturalearth", "pov:<code>" (see :data:`POV_COUNTRIES`), "builtin" or "none";
    - ``coastlines``: draw coastlines;
    - ``states``: states / provinces (Natural Earth admin-1, 1:50m: USA, Canada, Australia,
      Brazil… ; built-in fallback: the Americas and Australia);
    - ``china``: official Chinese national and provincial boundaries from the cnmaps package;
    - ``extra_files``: user shapefiles (.shp) or GeoJSON files (.geojson / .json) drawn on top.
    """
    borders: str = "naturalearth"
    coastlines: bool = True
    states: bool = False
    china: bool = False
    extra_files: list = field(default_factory=list)
    color: str = "0.15"


_DEFAULT = MapStyle()


def set_default_style(style: MapStyle):
    global _DEFAULT
    _DEFAULT = style


def get_default_style() -> MapStyle:
    return _DEFAULT


def cnmaps_available() -> bool:
    try:
        import cnmaps  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Line sources (each returns a list of (N, 2) lon/lat arrays)
# ---------------------------------------------------------------------------

_BUILTIN = None
_CACHE: dict = {}
_NE_ONLINE = None      # None = not tried; False = Natural Earth unavailable in this session


def builtin_lines(kind: str) -> list:
    """Outlines shipped with ZeFir: "coast", "borders" or "states"."""
    global _BUILTIN
    if _BUILTIN is None:
        path = os.path.join(os.path.dirname(__file__), "data", "world_outlines.npz")
        with np.load(path) as d:
            _BUILTIN = {}
            for key in ("coast", "borders", "states"):
                if f"{key}_xy" in d:
                    xy, idx = d[f"{key}_xy"], d[f"{key}_idx"]
                    _BUILTIN[key] = [xy[idx[i]:idx[i + 1]] for i in range(len(idx) - 1)]
    return _BUILTIN.get(kind, [])


def _geometry_lines(geom) -> list:
    """Lines (boundaries) of a shapely geometry."""
    out = []
    gt = geom.geom_type
    if gt in ("Polygon",):
        out.append(np.asarray(geom.exterior.coords)[:, :2])
        out += [np.asarray(r.coords)[:, :2] for r in geom.interiors]
    elif gt == "LineString" or gt == "LinearRing":
        out.append(np.asarray(geom.coords)[:, :2])
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            out += _geometry_lines(g)
    return out


def _shp_lines(path: str) -> list:
    """Lines of a shapefile (polygon outlines or lines), read with pyshp."""
    import shapefile
    out = []
    with shapefile.Reader(path) as r:
        for shp in r.iterShapes():
            pts = np.asarray(shp.points, dtype=float)
            if not len(pts):
                continue
            parts = list(shp.parts) + [len(pts)]
            for a, b in zip(parts[:-1], parts[1:]):
                if b - a >= 2:
                    out.append(pts[a:b, :2])
    return out


def _geojson_lines(path: str) -> list:
    """Lines of a GeoJSON file (standard library only)."""
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)

    def geoms(obj):
        t = obj.get("type")
        if t == "FeatureCollection":
            for ft in obj["features"]:
                yield from geoms(ft)
        elif t == "Feature":
            if obj.get("geometry"):
                yield from geoms(obj["geometry"])
        elif t == "GeometryCollection":
            for g in obj["geometries"]:
                yield from geoms(g)
        else:
            yield obj

    out = []
    for g in geoms(gj):
        t, c = g.get("type"), g.get("coordinates")
        rings = {"LineString": [c], "MultiLineString": c, "Polygon": c,
                 "MultiPolygon": [r for poly in (c or []) for r in poly]}.get(t, [])
        out += [np.asarray(r, dtype=float)[:, :2] for r in rings if len(r) >= 2]
    return out


def read_lines_file(path: str) -> list:
    """Lines of a user file: shapefile (.shp, needs pyshp, installed with cartopy) or GeoJSON."""
    key = ("file", os.path.abspath(path), os.path.getmtime(path))
    if key not in _CACHE:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".shp":
            try:
                lines = _shp_lines(path)
            except ImportError:
                raise ValueError("Reading shapefiles needs the pyshp package (installed with cartopy); "
                                 "convert the file to GeoJSON or install cartopy.") from None
        elif ext in (".geojson", ".json"):
            lines = _geojson_lines(path)
        else:
            raise ValueError(f"Unsupported map file: {os.path.basename(path)} (use .shp or .geojson)")
        _CACHE[key] = lines
    return _CACHE[key]


def _natural_earth_path(name: str, resolution: str, category: str = "cultural") -> str:
    """Local path of a Natural Earth shapefile, downloaded on first use (cartopy cache)."""
    from cartopy.io import shapereader
    try:
        return shapereader.natural_earth(resolution=resolution, category=category, name=name)
    except Exception:
        pass
    # second source: the Natural Earth CDN, saved in cartopy's data folder
    import cartopy
    import urllib.request
    folder = os.path.join(cartopy.config["data_dir"], "shapefiles", "natural_earth", category)
    os.makedirs(folder, exist_ok=True)
    shp = os.path.join(folder, f"ne_{resolution}_{name}.shp")
    if not os.path.exists(shp):
        url = f"https://naciscdn.org/naturalearth/{resolution}/{category}/ne_{resolution}_{name}.zip"
        zpath = shp[:-4] + ".zip"
        urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(folder)
        os.remove(zpath)
    return shp


def natural_earth_lines(name: str, resolution: str, category: str = "cultural") -> list:
    key = ("ne", name, resolution, category)
    if key not in _CACHE:
        _CACHE[key] = _shp_lines(_natural_earth_path(name, resolution, category))
    return _CACHE[key]


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _clip_lines(lines, extent, pad=10.0):
    if extent is None:
        return lines
    x0, x1, y0, y1 = extent
    return [s for s in lines if s[:, 0].max() >= x0 - pad and s[:, 0].min() <= x1 + pad
            and s[:, 1].max() >= y0 - pad and s[:, 1].min() <= y1 + pad]


def _simplify(lines, extent):
    """Drop points closer than ~1/1500 of the map width (fast drawing of 1:10m layers)."""
    if extent is None:
        return lines
    tol = max(extent[1] - extent[0], extent[3] - extent[2]) / 1500
    try:
        from shapely.geometry import LineString
    except ImportError:
        return lines
    out = []
    for s in lines:
        if len(s) > 50:
            s = np.asarray(LineString(s).simplify(tol, preserve_topology=False).coords)
        if len(s) >= 2:
            out.append(s)
    return out


def _draw_lines(ax, lines, extent, color, lw, zorder=2.5):
    from matplotlib.collections import LineCollection
    lines = _simplify(_clip_lines(lines, extent), extent)
    if not lines:
        return
    kw = {}
    if hasattr(ax, "projection"):
        import cartopy.crs as ccrs
        kw["transform"] = ccrs.PlateCarree()
    ax.add_collection(LineCollection(lines, colors=color, linewidths=lw, zorder=zorder, **kw),
                      autolim=False)


def _ne_or_builtin(ax, extent, ne_name, ne_res, builtin_kind, color, lw, category="cultural"):
    """Natural Earth layer if it can be obtained (and cartopy is installed), built-in otherwise."""
    global _NE_ONLINE
    if hasattr(ax, "projection") and _NE_ONLINE is not False:
        try:
            _draw_lines(ax, natural_earth_lines(ne_name, ne_res, category), extent, color, lw)
            _NE_ONLINE = True
            return "naturalearth"
        except Exception:
            _NE_ONLINE = False
            warnings.warn("Natural Earth outlines unavailable (no connection?): built-in outlines used.")
    _draw_lines(ax, builtin_lines(builtin_kind), extent, color, lw)
    return "builtin"


def _draw_cnmaps(ax, extent, color):
    """Official Chinese national (with the South China Sea) and provincial boundaries."""
    if not hasattr(ax, "projection"):
        warnings.warn("cnmaps boundaries need cartopy.")
        return
    from cnmaps import get_adm_maps
    for level, lw in (("国", 0.9), ("省", 0.4)):
        key = ("cnmaps", level)
        if key not in _CACHE:
            try:
                maps = get_adm_maps(country="中国", level=level, only_polygon=True)
            except TypeError:
                maps = get_adm_maps(level=level, only_polygon=True)
            geoms = maps if isinstance(maps, (list, tuple)) else [maps]
            lines = []
            for g in geoms:
                g = getattr(g, "geometry", g)
                if isinstance(g, dict):
                    g = g.get("geometry", g)
                try:
                    lines += _geometry_lines(g)
                except Exception:
                    continue
            _CACHE[key] = lines
        _draw_lines(ax, _CACHE[key], extent, color, lw, zorder=2.6)


def draw_background(ax, extent=None, style: MapStyle | None = None) -> list[str]:
    """Draw the map background of ``style`` (default style if None). Returns notes about the
    sources actually used (e.g. when a fallback was needed)."""
    style = style or _DEFAULT
    notes = []
    col = style.color
    if style.coastlines:
        _ne_or_builtin(ax, extent, "coastline", "50m", "coast", col, 0.6, category="physical")
    b = style.borders or "none"
    if b == "naturalearth":
        _ne_or_builtin(ax, extent, "admin_0_boundary_lines_land", "50m", "borders", "0.3", 0.45)
    elif b.startswith("pov:"):
        code = b[4:]
        try:
            if not hasattr(ax, "projection"):
                raise RuntimeError("needs cartopy")
            _draw_lines(ax, natural_earth_lines(f"admin_0_countries_{code}", "10m"), extent, "0.3", 0.45)
        except Exception as e:
            why = "needs cartopy" if "cartopy" in str(e) else "could not be downloaded"
            notes.append(f"{POV_COUNTRIES.get(code, code)} point of view {why}; built-in borders used.")
            _draw_lines(ax, builtin_lines("borders"), extent, "0.3", 0.45)
    elif b == "builtin":
        _draw_lines(ax, builtin_lines("borders"), extent, "0.3", 0.45)
    if style.states:
        _ne_or_builtin(ax, extent, "admin_1_states_provinces_lines", "50m", "states", "0.45", 0.3)
    if style.china:
        try:
            _draw_cnmaps(ax, extent, "0.1")
        except ImportError:
            notes.append("cnmaps is not installed (pip install cnmaps): Chinese boundaries not drawn.")
        except Exception as e:
            notes.append(f"cnmaps boundaries not drawn: {e}")
    for path in style.extra_files or []:
        try:
            _draw_lines(ax, read_lines_file(path), extent, "#7a1f5c", 0.7, zorder=2.7)
        except Exception as e:
            notes.append(f"{os.path.basename(path)} not drawn: {e}")
    for n in notes:
        warnings.warn(n)
    return notes
