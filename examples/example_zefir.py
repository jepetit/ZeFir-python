"""ZeFir (Python) example on the example data shipped with ZeFir for Igor.

Set EXAMPLE_DIR below (or pass the folder as the first command-line argument),
then run the script. Figures are also saved in the ./figures folder.
"""
import os
import sys

import matplotlib.pyplot as plt

import zefir
from zefir import plots, explore

EXAMPLE_DIR = r"D:\Documents\Dvpt Igor\JeanEudes\ZeFir\zip\Example"

ex = sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_DIR
out = "figures"
os.makedirs(out, exist_ok=True)

# ---------------------------------------------------------------- Wind analysis
w = zefir.read_itx(os.path.join(ex, "Wind analysis", "NWR_data.itx"))
dates, ws, wd, no3 = w["utctime"], w["ws"], w["wd"], w["NO3"]

res = zefir.nwr(dates, no3, ws, wd, angular_res=5, radial_res=0.5, max_speed=30,
                k1=10, k2=3, ws_unit="m/s", pollutant="NO3")
plots.plot_wind_polar(res, "conc")
plt.savefig(f"{out}/nwr_conc.png", dpi=130, bbox_inches="tight")
plots.plot_wind_polar(res, "jp")
plt.savefig(f"{out}/nwr_jp.png", dpi=130, bbox_inches="tight")
plots.plot_wind_rect(res)
plt.savefig(f"{out}/nwr_rect.png", dpi=130, bbox_inches="tight")

# same analysis for winter only
res_djf = zefir.nwr(dates, no3, ws, wd, angular_res=5, radial_res=0.5, max_speed=30,
                    k1=10, k2=3, ws_unit="m/s", season="DJF", pollutant="NO3")

rose = zefir.pollution_rose(dates, no3, wd, angle_bin=30, conc_bin=1, max_conc=5, pollutant="NO3")
plots.plot_rose(rose)
plt.savefig(f"{out}/rose_no3.png", dpi=130, bbox_inches="tight")

explore.plot_overview(dates, no3, "NO3")
plt.savefig(f"{out}/explore_no3.png", dpi=110, bbox_inches="tight")

# ---------------------------------------------------------------- Back-trajectories
c = zefir.read_itx(os.path.join(ex, "Traj analysis", "Dundee_conc.itx"))
folder = os.path.join(ex, "Traj analysis", "traj_Dundee")
common = dict(cell_size=0.5, zone=(-60, 30, 30, 80),
              cutoff=zefir.CutOff(rain=True, rain_threshold=1),
              weighting=zefir.Weighting("discrete"), smooth=1, pollutant="SO2")

pscf = zefir.pscf(c["timeline"], c["SO2_avg"], folder, "trajDundee",
                  threshold_mode="percentile", percentile=75, **common)
plots.plot_traj_map(pscf)
plt.savefig(f"{out}/pscf_so2.png", dpi=130, bbox_inches="tight")
plots.plot_traj_map(pscf, "density")
plt.savefig(f"{out}/traj_density.png", dpi=130, bbox_inches="tight")
plots.plot_traj_stats(pscf)
plt.savefig(f"{out}/traj_stats.png", dpi=110, bbox_inches="tight")

cwt = zefir.cwt(c["timeline"], c["SO2_avg"], folder, "trajDundee", **common)
plots.plot_traj_map(cwt)
plt.savefig(f"{out}/cwt_so2.png", dpi=130, bbox_inches="tight")

trajs = zefir.load_trajectories(c["timeline"], folder, "trajDundee")
ok = [i for i, t in enumerate(trajs) if t is not None]
plots.plot_trajectories([trajs[i] for i in ok], color_by="conc", values=c["SO2_avg"][ok], cmap="Spectral_r")
plt.savefig(f"{out}/trajectories_conc.png", dpi=130, bbox_inches="tight")

# source area: mean, edge detection, travel time
mean, pct, mask = zefir.zone_edge_mean(cwt, -30, -10, 50, 62)
tt = zefir.travel_time(trajs, -30, -10, 50, 62)
print(f"PSCF: C_crit = {pscf.c_crit:.2f}")
print(f"Zone [-30,-10]x[50,62]: CWT mean = {mean:.2f}, {pct:.1f} % of the total")
print(f"Mean travel time from the zone: {tt.mean():.1f} h ({tt.notna().sum()} trajectories)")
cmp = zefir.compare_maps(pscf, cwt, mode="normalize")
print(f"PSCF vs CWT: Spearman {cmp.spearman:.3f}, Pearson {cmp.pearson:.3f}")

plt.show()
