"""Tests: comparison with naive (loop-based) re-implementations of the Igor code."""
import numpy as np
import pandas as pd
import pytest

from zefir import wind, traj
from zefir.io import Trajectory, igor_to_datetime, datetime_to_igor, traj_filename

rng = np.random.default_rng(0)
N = 400
DATES = pd.date_range("2011-01-01", periods=N, freq="3h")
WS = rng.gamma(2, 1.5, N)
WD = rng.uniform(0, 360, N)
C = np.abs(rng.normal(3, 2, N)) + (np.abs(((WD - 45 + 180) % 360) - 180) < 30) * 5


def _nwr_loops(conc, ws, wd, ares, rres, vmax, k1, k2, wsmin=0):
    """Literal translation of Run_WindA (loops)."""
    angle = np.arange(int(360 / ares)) * ares
    speed = np.arange(int(vmax / rres)) * rres
    mx = np.zeros((len(angle), len(speed)))
    jp = np.zeros_like(mx)
    rad = np.pi / 180
    for i, a in enumerate(angle):
        for j, s in enumerate(speed):
            num = den = 0.0
            for c, w, d in zip(conc, ws, wd):
                da = np.arccos(np.clip(np.cos(a * rad) * np.cos(d * rad) + np.sin(a * rad) * np.sin(d * rad), -1, 1)) / (k1 * rad)
                g = np.exp(-0.5 * da * da) * 0.3989422804014327
                x = (s - w) / k2
                e = max(0.75 * (1 - x * x), 0)
                num += g * e * c
                den += g * e
            mx[i, j] = num / den if den else np.nan
            jp[i, j] = den / (len(conc) * k1 * k2)
    low = jp < 1e-5
    mx[low] = 0
    jp[low] = 0
    mx[:, : int(wsmin / rres) + 1] = 0
    jp[:, : int(wsmin / rres) + 1] = 0
    return mx, jp


def test_nwr_matches_loops():
    sub = slice(0, 60)
    r = wind.nwr(DATES[sub], C[sub], WS[sub], WD[sub], angular_res=30, radial_res=1, max_speed=8, k1=20, k2=2)
    mx, jp = _nwr_loops(C[sub], WS[sub], WD[sub], 30, 1, 8, 20, 2)
    np.testing.assert_allclose(r.conc, mx, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(r.jp, jp, rtol=1e-10, atol=1e-14)


def test_nwr_finds_source_direction():
    r = wind.nwr(DATES, C, WS, WD, angular_res=5, radial_res=0.5, max_speed=10, k1=10, k2=1.5)
    i, _ = np.unravel_index(np.argmax(r.conc), r.conc.shape)
    assert abs(r.angle[i] - 45) <= 30


def test_ms_conversion_and_threshold():
    r1 = wind.nwr(DATES, C, WS, WD, angular_res=10, radial_res=1, max_speed=20, k1=10, k2=2, ws_unit="m/s", ws_min=0.5)
    r2 = wind.nwr(DATES[WS >= 0.5], C[WS >= 0.5], WS[WS >= 0.5] * 3.6, WD[WS >= 0.5],
                  angular_res=10, radial_res=1, max_speed=20, k1=10, k2=2, ws_min=0.5)
    np.testing.assert_allclose(r1.conc, r2.conc)


def test_season_filter():
    r = wind.nwr(DATES, C, WS, WD, angular_res=10, radial_res=1, max_speed=10, k1=10, k2=2, season="DJF")
    assert r.n_points == np.isin(DATES.month, (12, 1, 2)).sum()


def test_swim_runs_and_bounds():
    r = wind.swim(DATES, C, WS, WD, WS * 0.3 + 0.1, np.full(N, 15.0), angular_res=10, radial_res=1, max_speed=10)
    assert np.all(np.isfinite(r.conc)) and r.conc.max() > 0


def test_rose_sums_to_100():
    r = wind.pollution_rose(DATES, C, WD, angle_bin=30, conc_bin=2, max_conc=10)
    assert r.freq.shape == (12, 6)
    assert abs(r.freq.sum() - 100) < 1e-9


def test_suggest_smoothing_formula():
    k1, k2 = wind.suggest_smoothing(WD, WS)
    assert k1 > 0 and k2 > 0


def test_igor_dates_roundtrip():
    secs = np.array([3397680000.0, 3397690800.0])
    d = igor_to_datetime(secs)
    assert d[0] == pd.Timestamp("2011-09-01")
    np.testing.assert_allclose(datetime_to_igor(d), secs)
    assert traj_filename(pd.Timestamp("2014-09-01 07:00"), "trajDundee") == "trajDundee14090107"


def _fake_traj(lats, lons, heights=None, rain=None):
    n = len(lats)
    df = pd.DataFrame({"traj": 1, "lat": lats, "lon": lons,
                       "height": heights if heights is not None else np.full(n, 100.0),
                       "RAINFALL": rain if rain is not None else np.zeros(n)})
    return Trajectory("fake", df, ["RAINFALL"])


def test_pscf_cwt_cf_counts():
    dates = pd.date_range("2014-09-01", periods=3, freq="h")
    conc = np.array([1.0, 10.0, 100.0])
    trajs = [_fake_traj([50.1, 50.6, 51.1], [0.1, 0.1, 0.1]) for _ in range(3)]
    kw = dict(cell_size=0.5, zone=(0, 1, 50, 52), trajectories=trajs)
    p = traj.traj_analysis(dates, conc, "", "x", method="PSCF", threshold_mode="manual", c_crit=5, **kw)
    c = traj.traj_analysis(dates, conc, "", "x", method="CWT", **kw)
    f = traj.traj_analysis(dates, conc, "", "x", method="CF", **kw)
    i, j = 0, 0  # cell (0..0.5, 50..50.5)
    assert p.n[i, j] == 3
    assert p.result[i, j] == pytest.approx(2 / 3)
    assert c.result[i, j] == pytest.approx(37.0)
    assert f.result[i, j] == pytest.approx(10.0)


def test_rain_cutoff():
    t = _fake_traj([50, 51, 52, 53, 54, 55], [0] * 6, rain=[0, 0, 0, 0, 2, 0])
    df, flags = traj.apply_cutoff(t, traj.CutOff(rain=True, rain_threshold=1))
    assert flags["rain"] and len(df) == 4
    # trajectory reduced to 2 points or fewer: skipped (as in Igor)
    t2 = _fake_traj([50, 51, 52, 53], [0] * 4, rain=[0, 0, 2, 0])
    assert traj.apply_cutoff(t2, traj.CutOff(rain=True, rain_threshold=1))[0] is None


def test_weighting_discrete():
    w = traj.Weighting()
    ln = np.array([0.0, 0.3, 0.5, 0.7, 1.0])
    np.testing.assert_allclose(w(ln), [0.175, 0.175, 0.475, 0.725, 1.0])


def test_multisite_and_compare():
    dates = pd.date_range("2014-09-01", periods=2, freq="h")
    trajs = [_fake_traj([50.1, 50.6, 50.6], [0.1, 0.6, 0.6]), _fake_traj([50.1, 50.1, 50.1], [0.1, 0.6, 0.6])]
    a = traj.traj_analysis(dates, [1, 3], "", "x", method="CWT", cell_size=0.5, zone=(0, 1, 50, 51), trajectories=trajs)
    ms = traj.multisite_merge([a, a])
    np.testing.assert_allclose(ms.result, a.result)
    cmp = traj.compare_maps(a, ms)
    assert cmp.pearson == pytest.approx(1.0)


def test_periods_filter():
    from zefir.filters import data_mask
    d = pd.date_range("2020-01-01", periods=10, freq="D")
    c = np.arange(10.0)
    m = data_mask(d, c, periods=[("2020-01-02", "2020-01-03"), ("2020-01-08", "2020-01-09")])
    assert list(np.nonzero(m)[0]) == [1, 2, 7, 8]
    assert data_mask(d, c, periods=[]).all()


def test_read_table_french_csv_and_xlsx(tmp_path):
    from zefir.tables import read_table, read_xlsx_basic
    d = pd.date_range("2014-09-01", periods=30, freq="h")
    df = pd.DataFrame({"Date": d, "SO2 (µg/m³)": np.linspace(0.5, 3, 30)})
    fr = df.assign(Date=df.Date.dt.strftime("%d/%m/%Y %H:%M")).to_csv(sep=";", index=False, decimal=",")
    (tmp_path / "fr.csv").write_bytes(fr.encode("cp1252"))
    r = read_table(str(tmp_path / "fr.csv"))
    assert r["Date"][0] == pd.Timestamp("2014-09-01") and r["SO2 (µg/m³)"][-1] == pytest.approx(3.0)
    pytest.importorskip("openpyxl")
    df.to_excel(tmp_path / "book.xlsx", index=False)
    (tmp_path / "book.csv").write_bytes((tmp_path / "book.xlsx").read_bytes())   # Excel file named .csv
    for name in ("book.xlsx", "book.csv"):
        r = read_table(str(tmp_path / name))
        assert r["Date"][5] == d[5]
    b = read_xlsx_basic(str(tmp_path / "book.xlsx"))     # built-in reader, no openpyxl
    assert b["Date"].iloc[5] == d[5] and b.iloc[-1, 1] == pytest.approx(3.0)


def test_align_on_dates_and_ext_nan():
    from zefir.filters import align_on_dates, data_mask
    src = pd.date_range("2020-01-01", periods=48, freq="h")
    tgt = pd.date_range("2020-01-01", periods=16, freq="3h")
    out = align_on_dates(src, np.arange(48.0), tgt)
    np.testing.assert_allclose(out, np.arange(0, 48, 3.0))
    far = align_on_dates(src, np.arange(48.0), pd.DatetimeIndex(["2021-01-01"]))
    assert np.isnan(far[0])
    m = data_mask(tgt, np.ones(16), ext=np.r_[np.nan, np.ones(15)], ext_min=0)
    assert not m[0] and m[1:].all()


def test_calendar_filters():
    from zefir.filters import data_mask
    d = pd.date_range("2011-01-01", "2013-12-31 23:00", freq="h")
    c = np.ones(len(d))
    m = data_mask(d, c, years=[2012], months=[1, 2, 12], weekdays=[0, 1, 2, 3, 4], hours=[6, 7, 8])
    exp = (d.year == 2012) & np.isin(d.month, [1, 2, 12]) & (d.dayofweek < 5) & np.isin(d.hour, [6, 7, 8])
    assert (m == exp).all()
    assert (data_mask(d, c, seasons=["JJA"]) == np.isin(d.month, [6, 7, 8])).all()
    assert not data_mask(d, c, hours=[]).any()
    assert data_mask(d, c, years=None).all()


def test_basemaps_files_and_builtin(tmp_path):
    import json
    from zefir import basemaps
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "MultiPolygon", "coordinates": [
            [[[0, 0], [1, 0], [1, 1], [0, 0]]], [[[5, 5], [6, 5], [6, 6], [5, 5]]]]}},
        {"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": [[0, 0], [2, 2]]}}]}
    (tmp_path / "a.geojson").write_text(json.dumps(gj))
    lines = basemaps.read_lines_file(str(tmp_path / "a.geojson"))
    assert len(lines) == 3 and lines[0].shape == (4, 2)
    shapefile = pytest.importorskip("shapefile")
    w = shapefile.Writer(str(tmp_path / "b"), shapeType=shapefile.POLYLINE)
    w.field("N", "C"); w.line([[[0, 0], [1, 1], [2, 0]]]); w.record("x"); w.close()
    assert basemaps.read_lines_file(str(tmp_path / "b.shp"))[0].shape == (3, 2)
    for kind in ("coast", "borders", "states"):
        assert len(basemaps.builtin_lines(kind)) > 100
    assert ("pov:chn", "Natural Earth – China point of view") in basemaps.border_choices()


def test_dispersion_along_trajectory():
    dates = pd.date_range("2014-09-01", periods=2, freq="h")
    lat = np.linspace(50.25, 50.25, 10)
    lon = np.linspace(0.25, 9.25, 10)
    df = pd.DataFrame({"traj": 1, "lat": lat, "lon": lon, "height": 100.0, "age": -np.arange(10.0)})
    trajs = [Trajectory("a", df, []), Trajectory("b", df, [])]
    kw = dict(method="CWT", cell_size=0.5, zone=(-10, 20, 40, 60), trajectories=trajs)
    r0 = traj.traj_analysis(dates, [1.0, 3.0], "", "x", **kw)
    r1 = traj.traj_analysis(dates, [1.0, 3.0], "", "x", dispersion=0.05, dispersion_samples=200,
                            dispersion_seed=1, **kw)
    assert r0.n.sum() == 20 and r1.n.sum() == 2 * 10 * 200          # every sample counted
    assert (r1.n > 0).sum() > (r0.n > 0).sum()                       # spread over more cells
    v = r1.result[r1.n > 0]                                           # CWT stays between the two values
    assert v.min() >= 1.0 - 1e-9 and v.max() <= 3.0 + 1e-9
    assert (r1.m.sum() / r1.n.sum()) == pytest.approx(2.0)            # overall weighted mean
    r2 = traj.traj_analysis(dates, [1.0, 3.0], "", "x", dispersion=0.05, dispersion_samples=200,
                            dispersion_seed=1, **kw)
    np.testing.assert_array_equal(r1.n, r2.n)                         # same seed, same draw
    # arrival point (age 0) is not dispersed: its 200 samples stay in the site cell
    lonc, latc = r1.cell_centers()
    i, j = np.argmin(abs(lonc - 0.25)), np.argmin(abs(latc - 50.25))
    assert r1.n[i, j] >= 2 * 200


def test_dispersion_isotropic():
    dates = pd.date_range("2014-09-01", periods=1, freq="h")
    df = pd.DataFrame({"traj": 1, "lat": [60.25] * 3, "lon": [0.25] * 3, "height": 100.0,
                       "age": [0.0, -1.0, -40.0]})
    kw = dict(method="CWT", cell_size=0.5, zone=(-40, 40, 20, 85), dispersion=0.05,
              dispersion_samples=20000, dispersion_seed=3, trajectories=[Trajectory("a", df, [])])
    def spread(r):
        lonc, latc = r.cell_centers()
        w = r.n / r.n.sum()
        lo, la = np.meshgrid(lonc, latc, indexing="ij")
        return np.sqrt((w * (lo - (w * lo).sum()) ** 2).sum()), np.sqrt((w * (la - (w * la).sum()) ** 2).sum())
    sx0, sy0 = spread(traj.traj_analysis(dates, [1.0], "", "x", **kw))
    sx1, sy1 = spread(traj.traj_analysis(dates, [1.0], "", "x", dispersion_isotropic=True, **kw))
    assert sx0 / sy0 == pytest.approx(1.0, abs=0.1)        # same spread in degrees (Igor)
    assert sx1 / sy1 == pytest.approx(2.0, abs=0.2)        # 1 / cos(60°) = 2 in degrees of longitude


# ---------------------------------------------------------------- clusters
def _synthetic_trajs(n_per=15, seed=0):
    import pandas as pd
    from zefir.io import Trajectory
    rng = np.random.default_rng(seed)
    trajs, labels = [], []
    for k, ang in enumerate((0, 90, 180, 270)):
        for _ in range(n_per):
            h = np.arange(0, -49, -1.0)
            a = np.deg2rad(ang + rng.normal(0, 8))
            r = -h * (0.15 + rng.normal(0, 0.01))
            df = pd.DataFrame({"age": h, "lat": 50 + r * np.cos(a), "lon": 0 + r * np.sin(a) / np.cos(np.deg2rad(50)),
                               "height": 500.0})
            trajs.append(Trajectory("synthetic", df))
            labels.append(k + 1)
    dates = pd.date_range("2020-01-01", periods=len(trajs), freq="6h")
    return trajs, np.array(labels), dates


def test_cluster_ward_and_recut():
    from zefir import cluster
    trajs, lab, dates = _synthetic_trajs()
    res = cluster.cluster_trajectories(trajs, dates, n_clusters=4, hours=48)
    assert res.n_clusters == 4 and 4 in res.suggested
    ct = pd.crosstab(res.labels, lab)
    assert (ct.max(axis=1) == 15).all()
    r2 = cluster.recut(res, 2)
    assert r2.n_clusters == 2 and set(r2.labels) == {1, 2}
    assert len(res.means_dataframe()) > 0


def test_cluster_ml_and_files(tmp_path):
    from zefir import cluster
    trajs, lab, dates = _synthetic_trajs()
    clf = cluster.TrajectoryClassifier("nearest_mean", hours=48)
    assert clf.fit(trajs, lab, folds=3) > 0.95
    p = tmp_path / "m.zefir"
    clf.save(p)
    res = cluster.TrajectoryClassifier.load(p).predict(trajs, dates)
    assert (res.labels == lab).mean() > 0.95
    # CLUSLIST written like HYSPLIT: cluster, n members, y m d h, index, path
    lines = [f"{l:5d}{15:5d}{d.year % 100:5d}{d.month:5d}{d.day:5d}{d.hour:5d}{i + 1:7d} "
             f"/w/endpts/tdump{d:%y%m%d%H}_{i}" for i, (l, d) in enumerate(zip(lab, dates))]
    (tmp_path / "CLUSLIST_4").write_text("\n".join(lines) + "\n")
    got = cluster.labels_from_file(tmp_path / "CLUSLIST_4", dates)
    assert (got == lab).all()
    pd.DataFrame({"date": dates, "cluster": lab}).to_csv(tmp_path / "k.csv", index=False)
    assert (cluster.labels_from_file(tmp_path / "k.csv", dates) == lab).all()


def test_cluster_density():
    from zefir import cluster
    trajs, lab, dates = _synthetic_trajs()
    res = cluster.cluster_trajectories(trajs, dates, n_clusters=4, hours=48)
    lon_e, lat_e, d = cluster.cluster_density(res, cell=1.0)
    assert set(d) == {1, 2, 3, 4}
    for v in d.values():
        assert abs(v.sum() - 100) < 1e-6
    _, _, d2 = cluster.cluster_density(res, mode="trajectories", hours=24)
    assert all(abs(v.max() - 100) < 1e-6 for v in d2.values())   # every trajectory crosses the site cell


def test_cluster_density_window():
    from zefir import cluster
    trajs, lab, dates = _synthetic_trajs()
    res = cluster.cluster_trajectories(trajs, dates, n_clusters=4, hours=48)
    lon_e, lat_e, d = cluster.cluster_density(res, cell=1.0, extent=(-5, 5, 45, 55))
    assert lon_e[0] == -5 and lon_e[-1] == 5 and lat_e[0] == 45 and lat_e[-1] == 55
    assert all(0 < v.sum() < 100 for v in d.values())       # % still relative to the whole cluster
