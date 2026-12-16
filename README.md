# ZeFir – Python version (0.13.3)

Python port of the Igor Pro procedure **ZeFir v4**: wind analyses and
back-trajectory analyses, as a library and a graphical interface.

## Installation

ZeFir does not need Spyder or Anaconda: only Python 3.9+ and a few libraries
(numpy, scipy, pandas, matplotlib, and Qt for the interface).

**Windows, without Spyder**
1. Install Python from https://www.python.org (tick *Add python.exe to PATH*).
2. Double-click `install_windows.bat` once: it creates a private environment in the
   `.venv` folder next to it and installs ZeFir and its libraries.
   At the end it asks whether to install the official boundaries of China (cnmaps,
   about 450 MB, optional; `install_china_maps.bat` adds them later).
3. Double-click `ZeFir.bat` to start the interface (a desktop shortcut to it can be created).

**macOS / Linux**: `sh install_mac_linux.sh` once, then `.venv/bin/zefir-gui`.

**Any Python environment** (also Spyder with an external interpreter, Jupyter, VS Code…):

```bash
pip install -e "path/to/ZeFir_python[gui]"   # [gui] adds qtpy + PyQt5
pip install cartopy openpyxl                  # optional: map backgrounds, faster Excel reading
pip install cnmaps                            # optional: official boundaries of China (~450 MB)
zefir-gui                                     # or: python -m zefir.gui
```

In Spyder's standalone installer, adding the folder to the PYTHONPATH manager is enough
(Qt and the scientific libraries are already there).

Tests: `pytest tests`.

## Graphical interface

```python
from zefir.gui import launch
win = launch()
```

or open `examples/launch_zefir_gui.py` in Spyder and press F5
(from a terminal: `python -m zefir.gui`). The interface uses Qt, already shipped with Spyder.

- **Data**: load one or more files (.itx, .csv, .txt, .xlsx), then choose the dates,
  (the real format is detected from the content; .xlsx files are read even without
  openpyxl; CSV files with ";" and decimal commas are supported),
  the concentration and an optional external variable. Igor dates (seconds since
  1904) are recognised. *Explore concentration* shows the time series and box plots
  (diurnal, weekly, monthly, seasonal, diurnal per season); the *Same Y scale for all box
  plots* check box switches between one common automatic Y scale and each panel's own scale.
- **Filters**: period, concentration and external-variable thresholds, a **Calendar** table
  and periods drawn on a graph.
  - *Calendar*: check boxes for years (taken from the data), months, seasons, days of the
    week and hours. A point is kept if it matches a checked box in every column, e.g.
    2012–2013 × Dec–Feb × Mon–Fri × 06h–09h. To compare seasons, run one analysis per season.
  - Opening the tab shows the concentration time series on the right: data kept by all the
    filters are blue, excluded data are grey, and the colours update as soon as a filter changes.
    To keep only some periods, drag the mouse over the graph and click *Add period*; *Reset*
    removes them. If the graph tab is closed, *Show filter graph* opens it again.
  - All these settings are saved with the parameters (File menu).
- **Variables from another file** (external variable, wind data) are matched to the
  concentration dates by time (nearest date, within the time step of their own file),
  using the date column of their file; the Filters tab shows how many dates were matched.
- **Wind**: choice of the wind variables (speed and its unit, direction, σ for SWIM / SWIM-2),
  then NWR, SWIM, SWIM-2, pollution rose or Openair; *Suggest K1/K2* button.
- **Trajectories**: folder and prefix (detected automatically), PSCF/CWT/CF, cell size,
  zone (*Auto zone* button), cut-offs, weighting, smoothing, Enlarge;
  *Explore trajectories* (coloured by concentration, date or height).
  *Weighting*: a graph shows the weighting function (discrete steps or sigmoid) as a function of
  log10(n+1)/max and is updated while the coefficients are edited; the grey histogram shows the
  cells of the last trajectory result (`plots.plot_weighting()` in scripts).
  *Dispersion along the trajectory* (from the commented-out code of RunTraj in Igor): each
  endpoint is replaced by N random positions (default 100) drawn from a Gaussian centred on it,
  with σ = rate × hours since arrival (default rate 0.025 °/h, in latitude and longitude); each
  sample counts as an endpoint, so cell counts are in samples. Option: same spread in km in all
  directions (σ in longitude divided by cos(latitude); off = same σ in degrees, as in Igor). A random seed makes a run
  reproducible (the seed of each run is logged and saved in its parameters).
  *Map projection* (needs cartopy): equirectangular, Mercator, Lambert conformal conic,
  Albers equal-area conic, azimuthal equidistant, Lambert azimuthal equal-area,
  stereographic, orthographic (these four centred on the receptor site), Robinson, Mollweide.
  It applies to every new map; a rectangle drawn on a projected map is converted to the
  longitude/latitude box that contains it.
- **Map background** (Trajectories tab, saved with the parameters):
  - *Country borders*: Natural Earth de facto borders (default), the **point of view of one of
    31 countries** (Natural Earth 1:10m de jure borders: China, India, Russia, United States,
    Taiwan, Pakistan…; downloaded on first use), the built-in offline outlines, or none.
  - *Coastlines*; *States / provinces* (Natural Earth admin-1 at 1:50m: USA, Canada, Australia,
    Brazil…).
  - *China – official boundaries (cnmaps)*: national boundary with the South China Sea and the
    provinces, from the [cnmaps](https://pypi.org/project/cnmaps/) package
    (`pip install cnmaps`, needs cartopy).
  - *Extra layers*: your own shapefiles or GeoJSON files (longitude/latitude, WGS84), e.g.
    regional or administrative boundaries, emission areas…
  - Offline, behind a proxy or without cartopy, the low-resolution outlines shipped in
    `zefir/data` are used (GSHHG coastlines, WDB-II borders, states of the Americas and
    Australia, LGPL); the log says when a fallback was used.
- **Clusters**: clustering of back-trajectories, with three methods.
  The trajectories are those of the Trajectories tab (folder, prefix, extension), either at the
  dates of the concentration data (Data + Filters tabs) or all the files of the folder (date
  filters only). Settings: hours to cluster (48), endpoint interval, one trajectory in N.
  The number of clusters is suggested from the jumps of the total spatial variance (TSV):
  N is suggested when going from N to N−1 clusters increases the TSV by at least the
  chosen percentage (30 %, as `clusend`).
  Two steps: *1. Run clustering (TSV)* does the clustering (whole tree, from one cluster per
  trajectory down to one cluster) and shows the TSV curve with the suggested numbers;
  then choose the number of clusters and click *2. Make N clusters*, which only cuts the tree
  (fast: several N can be tried without recomputing).
  - *HYSPLIT (NOAA programs)*: give the HYSPLIT folder (the one containing `exec`).
    Step 1 copies the trajectories into a new sub-folder of `cluster/working`, writes
    INFILE and CCONTROL, runs `cluster` and `clusend` and shows the TSV curve; step 2 runs
    `cluslist`, `clusmem` and `trajmean` for the chosen N and reads the results
    (CLUSLIST_N, Cmean*_N.tdump).
  - *Python (open source)*: no executable. Ward clustering on the endpoints projected in km
    (azimuthal equidistant projection centred on the site), which minimises the same spatial
    variance as HYSPLIT; above 6000 trajectories it runs in two stages (k-means
    micro-clusters, then weighted Ward), which handles hundreds of thousands of
    trajectories. k-means is also available. Optional weight of the height.
  - *Machine learning*: train a model on known clusters (a cluster result of the session, a
    CSV file with a date column and a cluster column, or a HYSPLIT CLUSLIST file), check it
    by cross-validation (accuracy and confusion matrix), save / load it (`.zefir`), then
    predict the cluster of other trajectories (other years, other sites). Models: nearest
    mean trajectory (numpy), k nearest neighbours, random forest (scikit-learn).
  - Plots: TSV curve, mean trajectories (on the map projection and background of the
    Trajectories tab), trajectories coloured by cluster, concentration time series with the
    cluster of each date, concentration per cluster (box plots), monthly frequency, confusion
    matrix, and back-trajectory density per cluster: one map per cluster with the same colour
    scale (log by default) and the mean trajectory on top; density as % of the endpoints of the
    cluster (residence time) or % of its trajectories crossing each cell; cell size and number
    of hours before arrival can be chosen; map window = longitudes / latitudes of the
    Trajectories tab (default) or fitted to the trajectories (`zefir.cluster.cluster_density()`,
    `plots.plot_cluster_density()`). CSV export: one line per trajectory, plus mean trajectories, TSV and
    concentration statistics per cluster.
- **Results**: list of runs (show, CSV export + JSON parameters), comparison of two maps,
  multisite merging, source-area tools: rectangle selection on the map, mean,
  automatic detection, travel time.
- **File** menu: save / reload all panel parameters (JSON).
- Each plot opens in its own tab, with zoom and PNG/PDF/SVG export (disk icon).
  A bar above each result graph controls its colours: colour map, *reversed*, *min* / *max*
  of the colour scale (empty = automatic; values outside are shown with the end colours),
  *log* scale, and *Auto* to go back to the original look. Pollution roses and trajectory
  plots coloured by date or concentration offer the colour map choice.
- In the Spyder console, `win.results["Run1 – NWR NO3"]["obj"]` returns the result object.

## Scripting

```python
import zefir
from zefir import plots, explore

# --- Wind
w = zefir.read_itx("NWR_data.itx")                      # reads Igor .itx files (dates converted)
res = zefir.nwr(w["utctime"], w["NO3"], w["ws"], w["wd"],
                angular_res=5, radial_res=0.5, max_speed=30,
                k1=10, k2=3, ws_unit="m/s", season="DJF", pollutant="NO3")
plots.plot_wind_polar(res)          # estimated concentration
plots.plot_wind_polar(res, "jp")    # joint probability
res.to_dataframe().to_csv("nwr.csv")
explore.plot_overview(w["utctime"], w["NO3"], "NO3")    # box plots

# --- Trajectories
c = zefir.read_itx("Dundee_conc.itx")
r = zefir.pscf(c["timeline"], c["SO2_avg"], "traj_Dundee", "trajDundee",
               percentile=75, cell_size=0.5, zone=(-60, 30, 30, 80),
               cutoff=zefir.CutOff(rain=True, rain_threshold=1),
               weighting=zefir.Weighting("discrete"), smooth=1)
plots.plot_traj_map(r)
plots.plot_traj_map(r, "density")
plots.plot_traj_stats(r)
r2 = zefir.cwt(c["timeline"], c["SO2_avg"], "traj_Dundee", "trajDundee",
               dispersion=0.025, dispersion_samples=100, dispersion_seed=1)   # spread endpoints
plots.plot_traj_map(r, projection="Lambert conformal conic")   # see plots.PROJECTIONS
from zefir import basemaps                                     # map background for all maps
basemaps.set_default_style(basemaps.MapStyle(borders="pov:chn", states=True,
                                             extra_files=["my_regions.shp"]))
```

All `DataFilter()` filters are keyword arguments: `season`
("all", "DJF", "MAM", "JJA", "SON"), `start`, `end`, `conc_min`, `conc_max`,
`ext`, `ext_min`, `ext_max`, `periods=[(start, end), ...]` (periods to keep), and the
calendar lists `years`, `months` (1–12), `seasons`, `weekdays` (0 = Monday), `hours` (0–23).
Igor's "each" option is a loop:
`{s: zefir.nwr(..., season=s) for s in ["DJF", "MAM", "JJA", "SON"]}`.

A complete script is in `examples/example_zefir.py`.

## Igor → Python

| ZeFir (Igor) | Python |
|---|---|
| `DataFilter()` | `zefir.filters.data_mask()` |
| `Suggest_Smoothing` | `zefir.suggest_smoothing()` |
| `Run_WindA` (NWR) | `zefir.nwr()` |
| `Run_WindA` (SWIM-2) | `zefir.swim2()` |
| `Run_SWIM` | `zefir.swim()` |
| `Run_PolRose` / `ZF_WMNewRosePlot` | `zefir.pollution_rose()` + `plots.plot_rose()` |
| `Openair()` (through R) | `zefir.openair_polarplot()` + `plots.plot_openair()` |
| `Run_TrajA` (PSCF/CWT/CF) | `zefir.traj_analysis()` / `pscf()` / `cwt()` / `cf()` |
| TrajCutOff panel | `zefir.CutOff` |
| Weighting panel (discrete / sigmoidal) | `zefir.Weighting` |
| `Enlarge_W` | `enlarge_hours` argument |
| `Run_MS` | `zefir.multisite_merge()` |
| `CompareMaps` | `zefir.compare_maps()` + `plots.plot_comparison()` |
| Marquee: Integrated Mean | `zefir.zone_mean()` |
| Marquee: Detect Edge | `zefir.zone_edge_mean()` |
| Marquee: Travel Time | `zefir.travel_time()` |
| Explore Traj | `plots.plot_trajectories(color_by="date" / "height" / "conc")` |
| ExploreVar (TS, diurnal, weekly, monthly, seasonal) | `zefir.explore.profiles()` / `plot_overview()` |
| TrajStat graph | `plots.plot_traj_stats()` |
| Cluster (HYSPLIT: MakeINFILE, CCONTROL, cluster, clusend, cluslist, clusmem, trajmean) | `zefir.cluster.HysplitCluster` |
| Cluster without HYSPLIT | `zefir.cluster.cluster_trajectories()` / `recut()` |
| Cluster prediction (new) | `zefir.cluster.TrajectoryClassifier` |

## Not ported yet

- HYSPLIT module for the trajectory computation (SETUP/CONTROL, GDAS download).
  Clustering is ported (Clusters tab); the HYSPLIT cluster programs were tested with
  simulated executables only, not with the real NOAA ones.
- Reweighting (`RW_*`).
- Igor's `W_Geometries` map background: replaced by coastlines and country borders
  (Natural Earth through cartopy when it can be downloaded, otherwise built-in outlines).

## Differences to check against Igor

The Python code reproduces Igor's behaviour, including in the cases below.
Some of them look like bugs and may be corrected later.

1. **SWIM angular kernel**: `exp(-0.5·Δθ²/σθ)`, where σθ is not squared
   (whereas the speed is normalised by σws).
2. **Wind speed threshold `ws_min`**: applied in the input unit (before the ×3.6
   conversion), while the first columns are zeroed on the km/h grid. The speed-0
   column is always set to zero, even with `ws_min = 0`.
3. **Suggest_Smoothing**: K2 is computed on the unconverted speeds, with a factor of 10.
4. **Run_MS**: `tempCheck = 0` sets the whole wave instead of `tempCheck[i]`, so only
   the last folder decides whether the result is CF. In Python: CF only if all
   results are CF.
5. **Openair**: `limits` is used both as the colour-scale limit (in R) and as the
   maximum wind speed of the plot. They are separate settings in Python.
6. **Rain cut-off**: if it is already raining at arrival (rain[0] ≥ threshold), the
   first crossing is falling and the trajectory is not cut, contrary to the code comment.
7. **Trajectories with 2 points or fewer** are always skipped.
8. **Cut point** (FindLevel returns a fractional x): Python keeps the points before
   the first point ≥ threshold.
9. **PSCF percentile**: `numpy.percentile` (linear interpolation). WaveMetrics'
   `fWavePercentile` may give a slightly different C_crit.
10. **`f_smooth` smoothing**: binomial smoothing along both directions, mirrored
    edges. Without `/DIM`, Igor's `Smooth` on a matrix might treat it as a 1D vector.
11. **External variable with no value (NaN)**: when an external-variable limit is set,
    these points are excluded in Python (in Igor, NaN comparisons let them through).
12. **Edge detection**: `ImageThreshold /M=1` is assumed to be the iterative (isodata) method.
13. **Cluster CCONTROL**: Igor writes the endpoint interval on line 2 and the trajectory skip
    on line 3; the NOAA order is hours, endpoint interval, skip, output folder. ZeFir for
    Python follows the NOAA order (the two lines are identical with the default values 1 / 1).

To validate, run the same analysis in Igor and in Python and compare `NWRmx` and
`Result_mx`: export the Igor results folder as `.itx`, `zefir.read_itx` reads it back.
