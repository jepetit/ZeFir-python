"""ZeFir (Python) – wind and back-trajectory analyses.

Python port of the ZeFir v4 Igor Pro procedure.

    from zefir import io, wind, traj, plots, explore
"""
from . import io, filters, wind, traj, plots, explore, basemaps  # noqa: F401
from .io import read_itx, read_tdump  # noqa: F401
from .tables import read_table  # noqa: F401
from .wind import nwr, swim, swim2, pollution_rose, suggest_smoothing, openair_polarplot  # noqa: F401
from .traj import (traj_analysis, pscf, cwt, cf, multisite_merge, compare_maps,  # noqa: F401
                   CutOff, Weighting, zone_mean, zone_edge_mean, travel_time, load_trajectories)

__version__ = "0.13.3"
