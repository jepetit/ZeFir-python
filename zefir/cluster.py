"""Back-trajectory cluster analysis.

Three methods share the same result object (:class:`ClusterResult`) and plots:

1. **HYSPLIT** (:class:`HysplitCluster`): the NOAA executables ``cluster``, ``clusend``,
   ``cluslist``, ``clusmem`` and ``trajmean`` are run as in ZeFir for Igor
   (RuncCluster_proc / CalculateMeanCluster): INFILE and CCONTROL are written, the programs
   are launched, then DELPCT, CLUSEND, CLUSLIST and the mean trajectories are read back.
2. **Python** (:func:`cluster_trajectories`): the same idea (Ward clustering, i.e. merging the
   clusters that increase the total spatial variance (TSV) the least) or k-means, with open
   source tools only (numpy / scipy). Large volumes use a two-stage scheme
   (k-means micro-clusters, then weighted Ward on them).
3. **Machine learning** (:class:`TrajectoryClassifier`): a model learns known cluster labels
   and predicts the cluster of new trajectories (nearest mean trajectory, k nearest
   neighbours or random forest).

Trajectories are compared over their first ``hours`` hours, every ``step`` hours, after
projecting the endpoints on an azimuthal equidistant plane centred on the receptor site
(distances in km).
"""
from __future__ import annotations

import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import Trajectory, read_tdump

EARTH_RADIUS_KM = 6371.0


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class ClusterResult:
    """Cluster analysis result.

    - ``labels``: cluster of each trajectory (1…N; 0 = not clustered), aligned with ``dates``;
    - ``means``: mean trajectory of each cluster, DataFrame with columns hours, lat, lon;
    - ``tsv``: DataFrame (n_clusters, tsv, pct_change) when available;
    - ``proba``: class probabilities (machine-learning predictions), shape (n, N).
    """
    method: str
    n_clusters: int
    dates: pd.DatetimeIndex
    labels: np.ndarray
    means: dict = field(default_factory=dict)
    conc: np.ndarray | None = None
    tsv: pd.DataFrame | None = None
    suggested: list = field(default_factory=list)
    proba: np.ndarray | None = None
    site: tuple | None = None
    trajectories: list | None = None
    params: dict = field(default_factory=dict)
    pollutant: str = ""

    @property
    def counts(self) -> pd.Series:
        s = pd.Series(self.labels).value_counts().sort_index()
        return s.reindex(range(0 if (self.labels == 0).any() else 1, self.n_clusters + 1), fill_value=0)

    @property
    def percentages(self) -> pd.Series:
        c = self.counts
        return 100 * c / c.sum()

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame({"date": self.dates, "cluster": self.labels})
        if self.conc is not None:
            df["conc"] = self.conc
        if self.proba is not None:
            for k in range(self.proba.shape[1]):
                df[f"p_cluster{k + 1}"] = self.proba[:, k]
        return df

    def means_dataframe(self) -> pd.DataFrame:
        rows = []
        for k, m in sorted(self.means.items()):
            d = m.copy()
            d.insert(0, "cluster", k)
            rows.append(d)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def conc_stats(self) -> pd.DataFrame:
        """Concentration percentiles (10, 25, 50, 75, 90) and mean per cluster (as in Igor)."""
        if self.conc is None:
            return pd.DataFrame()
        s = pd.Series(self.conc, index=self.labels).dropna()
        g = s.groupby(level=0)
        out = pd.DataFrame({f"p{p}": g.quantile(p / 100) for p in (10, 25, 50, 75, 90)})
        out["mean"] = g.mean()
        out["n"] = g.count()
        return out


# ---------------------------------------------------------------------------
# Trajectory preparation
# ---------------------------------------------------------------------------

def trajectory_files(folder, prefix, ext=""):
    """Trajectory files of a folder named prefix + yymmddhh + ext. Returns (dates, paths)."""
    pat = re.compile(re.escape(prefix) + r"(\d{8})" + re.escape(ext) + "$")
    rows = []
    for f in os.listdir(folder):
        m = pat.match(f)
        if m and os.path.isfile(os.path.join(folder, f)):
            try:
                rows.append((pd.to_datetime(m.group(1), format="%y%m%d%H"), os.path.join(folder, f)))
            except ValueError:
                continue
    rows.sort()
    return pd.DatetimeIndex([r[0] for r in rows]), [r[1] for r in rows]


def to_km(lat, lon, site):
    """Azimuthal equidistant projection centred on ``site`` (lat, lon): x, y in km."""
    p0, l0 = np.deg2rad(site[0]), np.deg2rad(site[1])
    p, l = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float))
    cosc = np.clip(np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l - l0), -1, 1)
    c = np.arccos(cosc)
    k = np.where(c < 1e-12, 1.0, c / np.where(np.sin(c) == 0, 1, np.sin(c)))
    x = EARTH_RADIUS_KM * k * np.cos(p) * np.sin(l - l0)
    y = EARTH_RADIUS_KM * k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(l - l0))
    return x, y


def endpoints(trajs, hours=48, step=1):
    """Endpoints at 0, step, 2·step … ``hours`` hours before arrival.

    Returns (lat, lon, height, kept) where lat/lon/height have shape (n_kept, n_points) and
    ``kept`` are the indices of the trajectories long enough (as HYSPLIT, shorter or missing
    trajectories are not clustered).
    """
    want = np.arange(0, hours + 1e-9, step)
    lat, lon, hgt, kept = [], [], [], []
    for i, t in enumerate(trajs):
        if t is None or len(t) == 0:
            continue
        d = t.data
        age = np.abs(d["age"].to_numpy()) if "age" in d.columns else np.arange(len(d), dtype=float)
        idx = {a: j for j, a in enumerate(np.round(age, 6))}
        rows = [idx.get(round(float(a), 6)) for a in want]
        if any(r is None for r in rows):
            continue
        la = d["lat"].to_numpy()[rows]
        lo = d["lon"].to_numpy()[rows]
        lo = lo[0] + (lo - lo[0] + 180) % 360 - 180         # continuous across the dateline
        lat.append(la)
        lon.append(lo)
        hgt.append(d["height"].to_numpy()[rows] if "height" in d.columns else np.zeros(len(rows)))
        kept.append(i)
    if not kept:
        raise ValueError(f"No trajectory covers {hours} h: reduce the hours to cluster")
    return np.array(lat), np.array(lon), np.array(hgt), np.array(kept)


def features(lat, lon, site, height=None, height_scale=0.0):
    """Feature matrix: x and y in km of each endpoint (and optionally height × scale)."""
    x, y = to_km(lat, lon, site)
    f = [x, y]
    if height is not None and height_scale:
        f.append(np.asarray(height, float) * height_scale)
    return np.concatenate(f, axis=1)


def mean_trajectories(lat, lon, labels, hours_axis, height=None):
    """Mean trajectory (lat, lon, height) of each cluster."""
    out = {}
    for k in np.unique(labels):
        if k <= 0:
            continue
        m = labels == k
        d = pd.DataFrame({"hours": -hours_axis, "lat": lat[m].mean(axis=0),
                          "lon": (lon[m].mean(axis=0) + 180) % 360 - 180})
        if height is not None:
            d["height"] = height[m].mean(axis=0)
        out[int(k)] = d
    return out


def total_spatial_variance(X, labels):
    """TSV: sum over clusters of the squared distances to the cluster mean (km²)."""
    tsv = 0.0
    for k in np.unique(labels):
        Xi = X[labels == k]
        tsv += ((Xi - Xi.mean(axis=0)) ** 2).sum()
    return tsv


def suggest_clusters(tsv: pd.DataFrame, pct=30.0, min_clusters=2, max_clusters=None):
    """Numbers of clusters after which merging further increases the TSV by more than ``pct`` %
    (the rule of HYSPLIT's clusend). Returns them sorted, largest jump first."""
    t = tsv.set_index("n_clusters")["pct_change"]
    cand = []
    for n in t.index:
        if n < min_clusters or (max_clusters and n > max_clusters):
            continue
        nxt = n - 1                 # going from n to n-1 clusters
        if nxt in t.index and t[nxt] >= pct:
            cand.append((t[nxt], n))
    return [n for _, n in sorted(cand, reverse=True)]


def _tsv_table(tsv_by_k):
    ks = sorted(tsv_by_k)
    rows = []
    for k in ks:
        prev = tsv_by_k.get(k + 1)
        pct = 100 * (tsv_by_k[k] - prev) / prev if prev else np.nan
        rows.append((k, tsv_by_k[k], pct))
    return pd.DataFrame(rows, columns=["n_clusters", "tsv", "pct_change"])


# ---------------------------------------------------------------------------
# Python clustering
# ---------------------------------------------------------------------------

def _kmeans(X, k, seed=0, n_init=5):
    try:
        from sklearn.cluster import KMeans, MiniBatchKMeans
        if len(X) > 50000:
            km = MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=4096).fit(X)
        else:
            km = KMeans(k, random_state=seed, n_init=n_init).fit(X)
        return km.labels_, km.cluster_centers_
    except ImportError:
        from scipy.cluster.vq import kmeans2
        best = None
        rng = np.random.default_rng(seed)
        for _ in range(n_init):
            c, lab = kmeans2(X, k, minit="++", seed=int(rng.integers(1 << 31)))
            sse = ((X - c[lab]) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, lab, c)
        return best[1], best[2]


def _weighted_ward(C, w):
    """Ward agglomeration of points C with weights w (Lance-Williams).
    Returns the merge list [(a, b, delta_sse)] in the scipy convention for node ids."""
    m = len(C)
    size = w.astype(float).copy()
    cent = C.astype(float).copy()
    active = np.ones(m, bool)
    ids = np.arange(m)
    merges = []
    # cost of merging i and j: w_i w_j / (w_i + w_j) * |c_i - c_j|^2
    for step in range(m - 1):
        a_idx = np.nonzero(active)[0]
        Ca, Wa = cent[a_idx], size[a_idx]
        d2 = ((Ca[:, None, :] - Ca[None, :, :]) ** 2).sum(-1)
        cost = (Wa[:, None] * Wa[None, :]) / (Wa[:, None] + Wa[None, :]) * d2
        np.fill_diagonal(cost, np.inf)
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        a, b = a_idx[i], a_idx[j]
        merges.append((ids[a], ids[b], cost[i, j]))
        cent[a] = (cent[a] * size[a] + cent[b] * size[b]) / (size[a] + size[b])
        size[a] += size[b]
        active[b] = False
        ids[a] = m + step
    return merges


def _cut(merges, n_leaves, k):
    """Labels 0..k-1 of the leaves after applying the first n_leaves-k merges."""
    parent = list(range(2 * n_leaves))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for s, (a, b, _) in enumerate(merges[: n_leaves - k]):
        new = n_leaves + s
        parent[find(int(a))] = new
        parent[find(int(b))] = new
    roots = [find(i) for i in range(n_leaves)]
    uniq = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([uniq[r] for r in roots])


def _relabel_by_size(labels):
    """Clusters numbered 1..N by decreasing size (cluster 1 = most frequent)."""
    order = pd.Series(labels).value_counts().index.tolist()
    mapping = {old: new + 1 for new, old in enumerate(order)}
    return np.array([mapping[v] for v in labels])


@dataclass
class _Tree:
    merges: list
    leaf_of_point: np.ndarray       # micro-cluster of each trajectory (identity for direct Ward)
    n_leaves: int
    base_sse: float                 # SSE inside micro-clusters (0 for direct Ward)


def build_ward_tree(X, max_direct=6000, n_micro=None, seed=0):
    """Ward tree of the trajectories. Above ``max_direct`` trajectories, two stages:
    k-means micro-clusters then weighted Ward on them (memory stays small)."""
    n = len(X)
    if n <= max_direct:
        from scipy.cluster.hierarchy import linkage
        Z = linkage(X, method="ward")
        merges = [(a, b, h * h / 2.0) for a, b, h in Z[:, :3]]   # scipy height = sqrt(2·ΔSSE)
        return _Tree(merges, np.arange(n), n, 0.0)
    m = n_micro or int(min(600, max(100, n // 50)))
    lab, cent = _kmeans(X, m, seed=seed, n_init=1)
    w = np.bincount(lab, minlength=m)
    keep = w > 0
    remap = -np.ones(m, int)
    remap[keep] = np.arange(keep.sum())
    lab, cent, w = remap[lab], cent[keep], w[keep]
    base = ((X - cent[lab]) ** 2).sum()
    return _Tree(_weighted_ward(cent, w), lab, len(cent), base)


def tsv_from_tree(tree, max_clusters=30):
    """TSV for 1..max_clusters clusters (sum of the merge costs left after each cut)."""
    costs = np.array([c for _, _, c in tree.merges])
    tot = tree.base_sse + costs.sum()
    out = {}
    n = tree.n_leaves
    for k in range(1, min(max_clusters, n) + 1):
        out[k] = tree.base_sse + costs[: n - k].sum()
    out[1] = tot
    return _tsv_table(out)


def cluster_trajectories(trajs, dates=None, *, n_clusters=None, method="ward", hours=48, step=1,
                         site=None, height_scale=0.0, max_clusters=30, pct=30.0, seed=0,
                         conc=None, pollutant="", max_direct=6000) -> ClusterResult:
    """Cluster back-trajectories with open-source tools.

    - ``method``: "ward" (HYSPLIT-like: minimum increase of the total spatial variance) or
      "kmeans";
    - ``hours`` / ``step``: part of the trajectories compared (as HYSPLIT's hours to cluster and
      endpoint interval);
    - ``n_clusters``: final number of clusters; None = first suggestion of the TSV curve;
    - ``height_scale``: weight of the endpoint height (km of distance per m of height;
      0 = horizontal position only, as HYSPLIT);
    - ``conc``: concentrations aligned with ``trajs`` (for the concentration plots).
    """
    lat, lon, hgt, kept = endpoints(trajs, hours, step)
    site = site or (float(lat[0, 0]), float(lon[0, 0]))
    X = features(lat, lon, site, hgt, height_scale)
    method = method.lower()
    t0 = time.time()
    if method.startswith("ward"):
        tree = build_ward_tree(X, max_direct=max_direct, seed=seed)
        tsv = tsv_from_tree(tree, max_clusters)
    elif method.startswith("k"):
        tsv_by_k = {}
        for k in range(1, min(max_clusters, len(X)) + 1):
            lab, c = _kmeans(X, k, seed=seed)
            tsv_by_k[k] = ((X - c[lab]) ** 2).sum()
        tsv = _tsv_table(tsv_by_k)
        tree = None
    else:
        raise ValueError(f"Unknown method: {method}")
    sugg = suggest_clusters(tsv, pct, 2, max_clusters)
    k = int(n_clusters or (sugg[0] if sugg else min(3, len(X))))
    if tree is not None:
        lab = _cut(tree.merges, tree.n_leaves, k)[tree.leaf_of_point]
    else:
        lab, _ = _kmeans(X, k, seed=seed)
    lab = _relabel_by_size(lab)
    hours_axis = np.arange(0, hours + 1e-9, step)
    all_labels = np.zeros(len(trajs), int)
    all_labels[kept] = lab
    d = pd.DatetimeIndex(dates) if dates is not None else pd.DatetimeIndex([pd.NaT] * len(trajs))
    return ClusterResult(
        "Ward (Python)" if tree is not None else "k-means (Python)", k, d, all_labels,
        mean_trajectories(lat, lon, lab, hours_axis, hgt), None if conc is None else np.asarray(conc, float),
        tsv, sugg, None, site, list(trajs),
        dict(method=method, hours=hours, step=step, height_scale=height_scale, pct=pct, seed=seed,
             n_trajectories=len(kept), two_stage=bool(tree is not None and tree.n_leaves < len(X)),
             seconds=round(time.time() - t0, 2)), pollutant)


def recut(result: ClusterResult, n_clusters: int) -> ClusterResult:
    """Same Python clustering with another number of clusters (recomputed quickly)."""
    p = result.params
    return cluster_trajectories(result.trajectories, result.dates, n_clusters=n_clusters,
                                method=p["method"], hours=p["hours"], step=p["step"], site=result.site,
                                height_scale=p.get("height_scale", 0.0), pct=p.get("pct", 30),
                                seed=p.get("seed", 0), conc=result.conc, pollutant=result.pollutant)


# ---------------------------------------------------------------------------
# HYSPLIT executables
# ---------------------------------------------------------------------------

def find_hysplit():
    """Usual HYSPLIT installation folders that exist on this computer."""
    cands = [r"C:\hysplit", r"C:\hysplit4", r"C:\Program Files\hysplit", os.path.expanduser("~/hysplit"),
             "/usr/local/hysplit", "/opt/hysplit", "/Applications/Hysplit"]
    return [c for c in cands if os.path.isdir(os.path.join(c, "exec"))]


class HysplitCluster:
    """Run the HYSPLIT cluster programs (as in ZeFir for Igor).

    ``hysplit_dir``: HYSPLIT folder (containing ``exec``); ``work_dir``: working folder
    (default ``<hysplit_dir>/cluster/working``). Each run uses a new sub-folder of it, so no
    file is ever deleted. Trajectory files are copied there with short names because the
    HYSPLIT programs do not accept spaces or long paths.
    """

    def __init__(self, hysplit_dir, work_dir=None, log=print):
        self.hysplit_dir = hysplit_dir
        self.exec_dir = os.path.join(hysplit_dir, "exec")
        self.work_root = work_dir or os.path.join(hysplit_dir, "cluster", "working")
        self.log = log
        self.run_dir = None
        self.files = []
        self.dates = None

    def exe(self, name):
        for cand in (name + ".exe", name):
            p = os.path.join(self.exec_dir, cand)
            if os.path.isfile(p):
                return p
        raise FileNotFoundError(f"HYSPLIT program '{name}' not found in {self.exec_dir}")

    def _run(self, args, check_file=None):
        cmd = [self.exe(args[0])] + list(args[1:])
        self.log("HYSPLIT: " + " ".join([os.path.basename(cmd[0])] + list(args[1:])))
        res = subprocess.run(cmd, cwd=self.run_dir, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, timeout=3600)
        failed = res.returncode not in (0, None) and args[0] != "clusend"
        if failed or (check_file and not os.path.exists(os.path.join(self.run_dir, check_file))):
            msg = (res.stdout or "") + (res.stderr or "")
            cm = os.path.join(self.run_dir, "CMESSAGE")
            if os.path.exists(cm):
                msg += open(cm, errors="replace").read()
            what = f"did not produce {check_file}" if check_file else f"failed (code {res.returncode})"
            raise RuntimeError(f"{args[0]} {what}:\n{msg.strip()[-1500:]}")
        return res

    def prepare(self, paths, dates, hours=48, endpoint_interval=1, skip=1):
        """Write the run folder: copied trajectories, INFILE and CCONTROL."""
        os.makedirs(self.work_root, exist_ok=True)
        self.run_dir = os.path.join(self.work_root, time.strftime("zefir_%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.run_dir, "endpts"), exist_ok=True)
        self.files, keep = [], []
        for i, (p, d) in enumerate(zip(paths, pd.DatetimeIndex(dates))):
            if p is None or not os.path.isfile(p):
                continue
            dst = os.path.join(self.run_dir, "endpts", f"tdump{d:%y%m%d%H}_{i:05d}")
            shutil.copyfile(p, dst)
            self.files.append(dst.replace("\\", "/"))
            keep.append(i)
        if not self.files:
            raise ValueError("No trajectory file to cluster")
        self.kept = np.array(keep)
        self.dates = pd.DatetimeIndex(dates)
        with open(os.path.join(self.run_dir, "INFILE"), "w", newline="\r\n" if os.name == "nt" else "\n") as f:
            f.write("\n".join(self.files) + "\n")
        odir = self.run_dir.replace("\\", "/").rstrip("/") + "/"
        # CCONTROL (NOAA order): hours to cluster, endpoint interval, trajectory skip, output dir, projection
        with open(os.path.join(self.run_dir, "CCONTROL"), "w") as f:
            f.write(f"{int(hours)}\n{int(endpoint_interval)}\n{int(skip)}\n{odir}\n0\n")
        if " " in self.run_dir:
            self.log("Warning: the working folder contains a space; HYSPLIT may not accept it.")
        return self.run_dir

    def run_cluster(self, pct=30, min_clusters=2, max_clusters=10, min_traj=0):
        """Run ``cluster`` and ``clusend``. Returns (TSV table, suggested numbers of clusters)."""
        self._run(["cluster"], check_file="DELPCT")
        tsv = read_delpct(os.path.join(self.run_dir, "DELPCT"))
        res = self._run(["clusend", "-iDELPCT", f"-n{min_clusters}", f"-a{max_clusters}", f"-t{min_traj}",
                         f"-p{int(pct)}", "-oCLUSEND"])
        if not os.path.exists(os.path.join(self.run_dir, "CLUSEND")):          # older syntax (ZeFir Igor)
            self._run(["clusend", "-iDELPCT", "-oCLUSEND", f"-{int(pct)}"])
        sugg = read_clusend(os.path.join(self.run_dir, "CLUSEND"))
        if not sugg:                       # clusend gave nothing: same rule applied to DELPCT here
            sugg = suggest_clusters(tsv, pct, min_clusters, max_clusters)
            self.log("clusend gave no suggestion: computed from DELPCT with the same rule.")
        return tsv, sugg

    def get_clusters(self, n_clusters, conc=None, pollutant="", tsv=None, suggested=None) -> ClusterResult:
        """Run ``cluslist``, ``clusmem`` and ``trajmean`` for ``n_clusters`` and read the results."""
        n = int(n_clusters)
        out = f"CLUSLIST_{n}"
        self._run(["cluslist", "-iCLUSTER", f"-n{n}", f"-o{out}"], check_file=out)
        self._run(["clusmem", f"-i{out}"])
        means = {}
        for k in range(1, n + 1):
            inp = f"TRAJ.INP.C{k}_{n}"
            if not os.path.exists(os.path.join(self.run_dir, inp)):
                continue
            tm = os.path.join(self.run_dir, "tmean")
            if os.path.exists(tm):
                os.remove(tm)
            self._run(["trajmean", f"-i+{inp}"])
            if os.path.exists(tm):
                dst = os.path.join(self.run_dir, f"Cmean{k}_{n}.tdump")
                os.replace(tm, dst)
                t = read_tdump(dst)
                means[k] = pd.DataFrame({"hours": t.data["age"].to_numpy() if "age" in t.data else
                                         -np.arange(len(t)), "lat": t.lat, "lon": t.lon,
                                         "height": t.height})
        lab_by_file = read_cluslist(os.path.join(self.run_dir, out))
        # trajectories not clustered (CLUSTERno) stay at 0
        labels = np.zeros(len(self.dates), int)
        names = {os.path.basename(f): i for f, i in zip(self.files, self.kept)}
        for fname, k in lab_by_file.items():
            i = names.get(os.path.basename(fname))
            if i is not None:
                labels[i] = k
        trajs = [None] * len(self.dates)
        for f, i in zip(self.files, self.kept):
            try:
                trajs[i] = read_tdump(f)
            except Exception:
                pass
        site = next(((t.lat[0], t.lon[0]) for t in trajs if t is not None), None)
        return ClusterResult("HYSPLIT", n, self.dates, labels, means,
                             None if conc is None else np.asarray(conc, float), tsv, suggested or [],
                             None, site, trajs, dict(run_dir=self.run_dir, hysplit_dir=self.hysplit_dir),
                             pollutant)


def _numeric_rows(path):
    rows = []
    for line in open(path, errors="replace"):
        tok = line.split()
        vals = []
        for t in tok:
            try:
                vals.append(float(t))
            except ValueError:
                vals = None
                break
        if vals:
            rows.append(vals)
    return rows


def read_delpct(path) -> pd.DataFrame:
    """DELPCT (percent change of the total spatial variance). As read by ZeFir for Igor:
    2nd value = number of clusters, 3rd value = % change."""
    rows = [r for r in _numeric_rows(path) if len(r) >= 3]
    df = pd.DataFrame({"n_clusters": [int(r[1]) for r in rows], "tsv": np.nan,
                       "pct_change": [r[2] for r in rows]})
    return df.sort_values("n_clusters").reset_index(drop=True)


def read_clusend(path):
    """Numbers of clusters suggested by clusend (first value of each line)."""
    if not os.path.exists(path):
        return []
    return [int(r[0]) for r in _numeric_rows(path) if r and r[0] >= 1]


def read_cluslist(path) -> dict:
    """CLUSLIST: {trajectory file: cluster number} (cluster = 1st value, file = last field)."""
    out = {}
    for line in open(path, errors="replace"):
        tok = line.split()
        if len(tok) < 2:
            continue
        try:
            out[tok[-1]] = int(float(tok[0]))
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------------------
# Machine learning
# ---------------------------------------------------------------------------

def sklearn_available():
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


MODELS = {"nearest_mean": "Nearest mean trajectory", "knn": "k nearest neighbours",
          "random_forest": "Random forest"}


class TrajectoryClassifier:
    """Learn known cluster labels and predict the cluster of new trajectories.

    Features: endpoint positions in km (azimuthal equidistant projection centred on the
    training site) over ``hours`` hours every ``step`` hours (optionally the height).
    Models: "nearest_mean" (assign to the closest mean trajectory, like HYSPLIT's clusters),
    "knn" (k nearest neighbours) and "random_forest" (needs scikit-learn).
    """

    def __init__(self, model="random_forest", hours=48, step=1, height_scale=0.0, k=5,
                 n_estimators=300, seed=0):
        if model not in MODELS:
            raise ValueError(f"Unknown model: {model}")
        if model == "random_forest" and not sklearn_available():
            raise ImportError("The random forest needs scikit-learn (pip install scikit-learn)")
        self.model, self.hours, self.step = model, hours, step
        self.height_scale, self.k, self.n_estimators, self.seed = height_scale, k, n_estimators, seed
        self.site = None
        self.classes_ = None
        self.cv_accuracy = None
        self.confusion = None
        self._fitted = None
        self.n_train = 0
        self.means = {}

    def _X(self, trajs):
        lat, lon, hgt, kept = endpoints(trajs, self.hours, self.step)
        return features(lat, lon, self.site, hgt, self.height_scale), kept, lat, lon

    def _make(self):
        if self.model == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(self.n_estimators, random_state=self.seed, n_jobs=-1)
        if self.model == "knn" and sklearn_available():
            from sklearn.neighbors import KNeighborsClassifier
            return KNeighborsClassifier(self.k, weights="distance")
        return None

    def _fit_arrays(self, X, y):
        m = self._make()
        if m is not None:
            m.fit(X, y)
            return m
        if self.model == "nearest_mean":
            return {c: X[y == c].mean(axis=0) for c in np.unique(y)}
        return (X, y)                                   # knn without scikit-learn

    def _predict_arrays(self, fitted, X):
        classes = np.array(sorted(self.classes_))
        if isinstance(fitted, dict):                    # nearest mean
            C = np.array([fitted[c] for c in classes])
            d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)
            w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / max(np.median(d2), 1e-9))
            return classes[np.argmin(d2, axis=1)], w / w.sum(axis=1, keepdims=True)
        if isinstance(fitted, tuple):                   # knn (numpy)
            Xt, yt = fitted
            d2 = ((X[:, None, :] - Xt[None]) ** 2).sum(-1)
            nn = np.argsort(d2, axis=1)[:, : self.k]
            proba = np.zeros((len(X), len(classes)))
            for j, c in enumerate(classes):
                proba[:, j] = (yt[nn] == c).sum(axis=1)
            proba /= proba.sum(axis=1, keepdims=True)
            return classes[np.argmax(proba, axis=1)], proba
        proba = fitted.predict_proba(X)
        full = np.zeros((len(X), len(classes)))
        for j, c in enumerate(fitted.classes_):
            full[:, list(classes).index(c)] = proba[:, j]
        return classes[np.argmax(full, axis=1)], full

    def fit(self, trajs, labels, folds=5):
        """Train on trajectories with known clusters (labels ≥ 1; 0 = ignored).
        Returns the cross-validated accuracy (fraction) and stores the confusion matrix."""
        labels = np.asarray(labels)
        sel = [i for i, (t, l) in enumerate(zip(trajs, labels)) if t is not None and l > 0]
        trajs = [trajs[i] for i in sel]
        labels = labels[sel]
        first = next(t for t in trajs if t is not None)
        self.site = (float(first.lat[0]), float(first.lon[0]))
        X, kept, lat, lon = self._X(trajs)
        y = labels[kept]
        self.classes_ = sorted(int(c) for c in np.unique(y))
        self.n_train = len(y)
        hours_axis = np.arange(0, self.hours + 1e-9, self.step)
        self.means = mean_trajectories(lat, lon, y, hours_axis)
        # cross-validation
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(y))
        folds = max(2, min(folds, int(np.bincount(y).max()) if len(y) else 2, len(y)))
        pred = np.zeros_like(y)
        for f in range(folds):
            test = order[f::folds]
            train = np.setdiff1d(order, test)
            if len(np.unique(y[train])) < 2:
                pred[test] = y[train][0]
                continue
            fitted = self._fit_arrays(X[train], y[train])
            pred[test], _ = self._predict_arrays(fitted, X[test])
        self.cv_accuracy = float((pred == y).mean())
        cls = self.classes_
        cm = np.zeros((len(cls), len(cls)), int)
        for t, p in zip(y, pred):
            cm[cls.index(t), cls.index(p)] += 1
        self.confusion = pd.DataFrame(cm, index=[f"C{c}" for c in cls], columns=[f"C{c}" for c in cls])
        self._fitted = self._fit_arrays(X, y)
        return self.cv_accuracy

    def predict(self, trajs, dates=None, conc=None, pollutant="") -> ClusterResult:
        """Predict the cluster of each trajectory (0 = too short / missing)."""
        if self._fitted is None:
            raise RuntimeError("Train the model first")
        X, kept, lat, lon = self._X(trajs)
        lab, proba = self._predict_arrays(self._fitted, X)
        labels = np.zeros(len(trajs), int)
        labels[kept] = lab
        full = np.full((len(trajs), len(self.classes_)), np.nan)
        full[kept] = proba
        hours_axis = np.arange(0, self.hours + 1e-9, self.step)
        d = pd.DatetimeIndex(dates) if dates is not None else pd.DatetimeIndex([pd.NaT] * len(trajs))
        return ClusterResult(f"ML: {MODELS[self.model]}", max(self.classes_), d, labels,
                             mean_trajectories(lat, lon, lab, hours_axis),
                             None if conc is None else np.asarray(conc, float), None, [], full, self.site,
                             list(trajs), dict(model=self.model, hours=self.hours, step=self.step,
                                               cv_accuracy=self.cv_accuracy, n_train=self.n_train),
                             pollutant)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "TrajectoryClassifier":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, TrajectoryClassifier):
            raise ValueError("Not a ZeFir trajectory model")
        return obj


def labels_from_file(path, dates):
    """Known clusters for ``dates`` from a file: HYSPLIT CLUSLIST (dates read from the file
    names, yymmddhh) or CSV/TXT with a date column and a cluster column."""
    dates = pd.DatetimeIndex(dates)
    txt = open(path, errors="replace").read(2000)
    by_date = {}
    if re.search(r"^\s*\d+\s+\d+\s+.*\S+\s*$", txt.splitlines()[0] if txt else "") and "," not in txt[:200]:
        for f, k in read_cluslist(path).items():
            m = re.search(r"(\d{8})(?!.*\d{8})", os.path.basename(f))
            if m:
                try:
                    by_date[pd.to_datetime(m.group(1), format="%y%m%d%H")] = k
                except ValueError:
                    pass
    else:
        from .tables import read_table
        t = read_table(path)
        dcol = next((k for k, v in t.items() if isinstance(v, pd.DatetimeIndex)), None)
        ccol = next((k for k in t if "clus" in k.lower()), None)
        if dcol is None or ccol is None:
            raise ValueError("The file needs a date column and a column whose name contains 'cluster'")
        by_date = dict(zip(t[dcol], np.asarray(t[ccol], float)))
    lab = np.array([int(by_date.get(d, 0) or 0) for d in dates])
    if not (lab > 0).any():
        raise ValueError("No date of the file matches the trajectories")
    return lab


# ---------------------------------------------------------------- density per cluster
def cluster_density(res, cell=1.0, mode="endpoints", hours=None, extent=None):
    """Back-trajectory density of each cluster on a lon/lat grid.

    ``mode="endpoints"``: % of the endpoints of the cluster in each cell (residence time).
    ``mode="trajectories"``: % of the trajectories of the cluster passing through each cell.
    ``hours``: only the first ``hours`` hours before arrival (None = whole trajectories).
    ``extent``: (lon_min, lon_max, lat_min, lat_max) of the grid; None = fitted to the trajectories.
    The percentages are always relative to the whole cluster (points outside the window count
    in the total).
    Returns (lon_edges, lat_edges, {cluster: array (n_lon, n_lat)}).
    """
    if not res.trajectories:
        raise ValueError("This cluster result does not keep its trajectories")
    pts = {}
    for t, k in zip(res.trajectories, res.labels):
        if t is None or k <= 0:
            continue
        d = t.data
        la, lo = d["lat"].to_numpy(float), d["lon"].to_numpy(float)
        if hours is not None and "age" in d.columns:
            m = np.abs(d["age"].to_numpy(float)) <= hours + 1e-9
            la, lo = la[m], lo[m]
        if len(lo):
            if extent is not None:                              # longitudes in [lon_min, lon_min + 360)
                lo = extent[0] + (lo - extent[0]) % 360
            else:
                lo = lo[0] + (lo - lo[0] + 180) % 360 - 180
        pts.setdefault(int(k), []).append((la, lo))
    if not pts:
        raise ValueError("No clustered trajectory")
    all_la = np.concatenate([p[0] for v in pts.values() for p in v])
    all_lo = np.concatenate([p[1] for v in pts.values() for p in v])
    if extent is not None:
        lon0, lon1, lat0, lat1 = (float(v) for v in extent)
        if lon1 <= lon0 or lat1 <= lat0:
            raise ValueError("Map window: the minimum must be lower than the maximum")
        lon1 = lon0 + np.ceil((lon1 - lon0) / cell - 1e-9) * cell
        lat1 = lat0 + np.ceil((lat1 - lat0) / cell - 1e-9) * cell
    else:
        pad = max(1.0, 2 * cell)                              # margin around the trajectories
        lon0, lon1 = np.floor((all_lo.min() - pad) / cell) * cell, np.ceil((all_lo.max() + pad) / cell) * cell
        lat0 = max(np.floor((all_la.min() - pad) / cell) * cell, -90.0)
        lat1 = min(np.ceil((all_la.max() + pad) / cell) * cell, 90.0)
    lon_e = np.arange(lon0, lon1 + cell / 2, cell)
    lat_e = np.arange(lat0, lat1 + cell / 2, cell)
    if len(lon_e) < 2:
        lon_e = np.array([lon0, lon0 + cell])
    if len(lat_e) < 2:
        lat_e = np.array([lat0, lat0 + cell])
    out = {}
    for k, v in sorted(pts.items()):
        h = np.zeros((len(lon_e) - 1, len(lat_e) - 1))
        if mode == "trajectories":
            for la, lo in v:
                h += np.histogram2d(lo, la, [lon_e, lat_e])[0] > 0
            h *= 100.0 / len(v)
        else:
            la = np.concatenate([p[0] for p in v])
            lo = np.concatenate([p[1] for p in v])
            h = np.histogram2d(lo, la, [lon_e, lat_e])[0] * 100.0 / len(la)
        out[k] = h
    return lon_e, lat_e, out
