"""ZeFir graphical interface (Qt) – equivalent of the ZeFir panel in Igor.

Launch:
    - from Spyder or a script:  from zefir.gui import launch; launch()
    - from a terminal:          python -m zefir.gui

Uses qtpy (shipped with Spyder) or, failing that, PyQt5 / PySide6.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from functools import wraps

import numpy as np
import pandas as pd

try:
    from qtpy import QtCore, QtGui, QtWidgets
except ImportError:  # pragma: no cover
    try:
        from PyQt5 import QtCore, QtGui, QtWidgets
    except ImportError:
        from PySide6 import QtCore, QtGui, QtWidgets

import matplotlib
from matplotlib.figure import Figure
import matplotlib.dates as mdates
from matplotlib.widgets import RectangleSelector, SpanSelector
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib import colors as mcolors
from matplotlib.collections import Collection
from matplotlib.image import AxesImage
from matplotlib import colormaps as mcolormaps

from . import basemaps, cluster, explore, plots, traj, wind
from .filters import in_periods as filters_in_periods, align_on_dates
from .io import igor_to_datetime, read_itx  # noqa: F401
from .tables import read_table

Qt = QtCore.Qt
NONE = "(none)"


# ---------------------------------------------------------------------------
# Reading data files
# ---------------------------------------------------------------------------

def load_table(path: str) -> dict:
    """Read a data file (.itx, .csv, .txt, .tsv, .dat, .xlsx) into {name: values}."""
    return read_table(path)


def is_date_like(v) -> bool:
    if isinstance(v, pd.DatetimeIndex):
        return True
    v = np.asarray(v)
    if v.dtype.kind != "f":
        return False
    med = np.nanmedian(v) if np.isfinite(v).any() else 0
    return 1e9 < med < 1e10       # Igor seconds (1935 → 2220)


def _num2ts(x) -> pd.Timestamp:
    """Matplotlib date number -> naive pandas Timestamp (rounded to the minute)."""
    return pd.Timestamp(mdates.num2date(x)).tz_localize(None).round("min")


def as_dates(v) -> pd.DatetimeIndex:
    return v if isinstance(v, pd.DatetimeIndex) else igor_to_datetime(v)


# ---------------------------------------------------------------------------
# Small Qt helpers
# ---------------------------------------------------------------------------

def dspin(value, lo, hi, decimals=2, step=None, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setValue(value)
    w.setSingleStep(step if step is not None else 10 ** -decimals if decimals else 1)
    if suffix:
        w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    w.setMaximumWidth(120)
    return w


def ispin(value, lo, hi):
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(value)
    w.setMaximumWidth(120)
    return w


def combo(items, current=None):
    w = QtWidgets.QComboBox()
    w.addItems(items)
    if current is not None:
        w.setCurrentText(current)
    return w


def opt_edit(placeholder="—"):
    w = QtWidgets.QLineEdit()
    w.setPlaceholderText(placeholder)
    w.setValidator(QtGui.QDoubleValidator())
    w.setMaximumWidth(90)
    return w


def opt_float(w: QtWidgets.QLineEdit):
    t = w.text().strip().replace(",", ".")
    return float(t) if t else None


def hrow(*widgets):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        if isinstance(w, str):
            lay.addWidget(QtWidgets.QLabel(w))
        elif w is None:
            lay.addStretch(1)
        else:
            lay.addWidget(w)
    return box


def group(title, layout):
    g = QtWidgets.QGroupBox(title)
    g.setLayout(layout)
    return g


def qdt_to_ts(w: QtWidgets.QDateTimeEdit) -> pd.Timestamp:
    return pd.Timestamp(w.dateTime().toString("yyyy-MM-ddTHH:mm:ss"))


def ts_to_qdt(ts) -> QtCore.QDateTime:
    return QtCore.QDateTime.fromString(pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S"), "yyyy-MM-ddTHH:mm:ss")


def map_figsize(extent, width=9.0, projection="Equirectangular", center=None):
    """Figure size matching the shape of the zone once projected."""
    ratio = plots.projected_aspect(extent, projection, center)
    return (width, float(np.clip(width * 0.8 * ratio + 1.6, 3.5, 9)))


def checklist(labels, values, height=170):
    """List of check boxes (all checked); item data = value."""
    lw = QtWidgets.QListWidget()
    for lab, val in zip(labels, values):
        it = QtWidgets.QListWidgetItem(str(lab))
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked)
        it.setData(Qt.UserRole, val)
        lw.addItem(it)
    lw.setFixedHeight(height)
    lw.setMinimumWidth(40)
    lw.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
    return lw


def checked_values(lw):
    """Checked values, or None when every box is checked (= no restriction)."""
    vals = [lw.item(i).data(Qt.UserRole) for i in range(lw.count())
            if lw.item(i).checkState() == Qt.Checked]
    return None if len(vals) == lw.count() else vals


def set_checked(lw, values=None):
    """Check the items whose value is in ``values`` (None = check all)."""
    lw.blockSignals(True)
    for i in range(lw.count()):
        it = lw.item(i)
        on = values is None or it.data(Qt.UserRole) in values
        it.setCheckState(Qt.Checked if on else Qt.Unchecked)
    lw.blockSignals(False)
    lw.itemChanged.emit(lw.item(0)) if lw.count() else None


def scroll(widget):
    s = QtWidgets.QScrollArea()
    s.setWidgetResizable(True)
    s.setWidget(widget)
    s.setFrameShape(QtWidgets.QFrame.NoFrame)
    return s


def guarded(fn):
    """Show errors in a dialog box instead of crashing the interface."""
    @wraps(fn)
    def wrapper(self, *a, **k):
        QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(Qt.WaitCursor))
        try:
            return fn(self, *a[: fn.__code__.co_argcount - 1], **k)
        except Exception as e:
            self.log(f"ERROR: {e}")
            self.log(traceback.format_exc(), echo=False)
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "ZeFir", str(e))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
    return wrapper


COLORMAPS = ["Spectral", "viridis", "plasma", "inferno", "magma", "cividis", "turbo", "jet",
             "rainbow", "RdYlBu", "RdBu", "coolwarm", "YlOrRd", "OrRd", "Reds", "Blues", "Greens",
             "Greys", "gist_ncar"]


def _color_mappables(fig):
    """Colour-mapped artists of a figure (maps, polar plots, images, scatter, line collections)."""
    out = []
    for ax in fig.axes:
        for art in ax.get_children():
            if isinstance(art, (Collection, AxesImage)) and art.get_array() is not None \
                    and getattr(art, "colorbar", None) is not None:
                out.append(art)
    return out


class StyleBar(QtWidgets.QWidget):
    """Controls of a result graph: colour map, reversed, min / max of the scale, log scale."""

    def __init__(self, fig, canvas):
        super().__init__()
        self.fig, self.canvas = fig, canvas
        self.mappables = _color_mappables(fig)
        m0 = self.mappables[0]
        self.orig = [(m.norm, m.cmap) for m in self.mappables]
        name = m0.cmap.name
        rev = name.endswith("_r")
        base = name[:-2] if rev else name
        self.cb_cmap = QtWidgets.QComboBox()
        self.cb_cmap.addItems(COLORMAPS if base in COLORMAPS else [base] + COLORMAPS)
        self.cb_cmap.setCurrentText(base)
        self.chk_rev = QtWidgets.QCheckBox("reversed")
        self.chk_rev.setChecked(rev)
        lo, hi = m0.get_clim()
        self.ed_min, self.ed_max = opt_edit(f"auto ({lo:.3g})"), opt_edit(f"auto ({hi:.3g})")
        self.chk_log = QtWidgets.QCheckBox("log")
        self.chk_log.setChecked(isinstance(m0.norm, mcolors.LogNorm))
        self.shared = getattr(fig, "zefir_shared_scale", False)   # one colour scale for all panels
        reset = QtWidgets.QToolButton()
        reset.setText("Auto")
        reset.setToolTip("Back to the automatic scale and the original colours")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        for w in (QtWidgets.QLabel("Colours:"), self.cb_cmap, self.chk_rev, QtWidgets.QLabel("  min"),
                  self.ed_min, QtWidgets.QLabel("max"), self.ed_max, self.chk_log, reset):
            lay.addWidget(w)
        lay.addStretch(1)
        self.cb_cmap.currentTextChanged.connect(self.apply)
        self.chk_rev.toggled.connect(self.apply)
        self.chk_log.toggled.connect(self.apply)
        self.ed_min.editingFinished.connect(self.apply)
        self.ed_max.editingFinished.connect(self.apply)
        reset.clicked.connect(self.reset)

    def reset(self):
        for w in (self.ed_min, self.ed_max):
            w.clear()
        self.chk_log.blockSignals(True)
        self.chk_log.setChecked(isinstance(self.orig[0][0], mcolors.LogNorm))
        self.chk_log.blockSignals(False)
        for m, (norm, cmap) in zip(self.mappables, self.orig):
            m.set_cmap(cmap)
            m.set_norm(norm)
            if not self.shared:
                m.autoscale()
        name = self.orig[0][1].name
        self.chk_rev.blockSignals(True)
        self.cb_cmap.blockSignals(True)
        self.chk_rev.setChecked(name.endswith("_r"))
        self.cb_cmap.setCurrentText(name[:-2] if name.endswith("_r") else name)
        self.chk_rev.blockSignals(False)
        self.cb_cmap.blockSignals(False)
        self.canvas.draw_idle()

    def apply(self, *_):
        name = self.cb_cmap.currentText() + ("_r" if self.chk_rev.isChecked() else "")
        vmin, vmax = opt_float(self.ed_min), opt_float(self.ed_max)
        bad = False
        for m, (norm0, cmap0) in zip(self.mappables, self.orig):
            cmap = mcolormaps[name].copy()
            cmap.set_bad(cmap0.get_bad())          # keep the grey / transparent empty cells
            cmap.set_under(cmap0.get_under() if vmin is None else cmap(0.0))
            cmap.set_over(cmap(1.0))
            m.set_cmap(cmap)
            arrs = self.mappables if self.shared else [m]
            data = np.concatenate([np.ma.masked_invalid(np.ma.asarray(a.get_array(), dtype=float)).compressed()
                                   for a in arrs])
            lo = vmin if vmin is not None else (data.min() if data.size else 0.0)
            hi = vmax if vmax is not None else (data.max() if data.size else 1.0)
            if self.chk_log.isChecked():
                pos = data[data > 0]
                lo = lo if lo > 0 else (pos.min() if pos.size else 1e-3)
            if not lo < hi:
                bad = True
                continue
            if self.chk_log.isChecked():
                m.set_norm(mcolors.LogNorm(lo, hi))
            elif isinstance(norm0, mcolors.TwoSlopeNorm) and lo < 0 < hi:
                m.set_norm(mcolors.TwoSlopeNorm(0, lo, hi))
            else:
                m.set_norm(mcolors.Normalize(lo, hi))
        style = "border: 1px solid #b00020;" if bad else ""
        for w in (self.ed_min, self.ed_max):
            w.setStyleSheet(style)
            w.setToolTip("min must be lower than max" if bad else "")
        self.canvas.draw_idle()


class CmapBar(QtWidgets.QWidget):
    """Colour-map choice for graphs drawn with discrete colours (pollution rose, trajectories):
    the graph is redrawn with the new colours."""

    def __init__(self, tab, draw, initial="Spectral_r"):
        super().__init__()
        self.tab, self.draw = tab, draw
        rev = initial.endswith("_r")
        base = initial[:-2] if rev else initial
        self.cb_cmap = QtWidgets.QComboBox()
        self.cb_cmap.addItems(COLORMAPS if base in COLORMAPS else [base] + COLORMAPS)
        self.cb_cmap.setCurrentText(base)
        self.chk_rev = QtWidgets.QCheckBox("reversed")
        self.chk_rev.setChecked(rev)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        for w in (QtWidgets.QLabel("Colours:"), self.cb_cmap, self.chk_rev):
            lay.addWidget(w)
        lay.addStretch(1)
        self.cb_cmap.currentTextChanged.connect(self.apply)
        self.chk_rev.toggled.connect(self.apply)

    def apply(self, *_):
        name = self.cb_cmap.currentText() + ("_r" if self.chk_rev.isChecked() else "")
        fig = self.tab.fig
        fig.clear()
        ret = self.draw(fig, name)
        if self.tab.kind == "map":
            self.tab.map_ax = ret
        self.tab.canvas.draw_idle()


class FigureTab(QtWidgets.QWidget):
    """Tab holding a matplotlib figure and its toolbar (zoom, PNG/PDF export…)."""

    def __init__(self, fig: Figure, result_name=None, kind=None, scrollable=False, extra=None):
        super().__init__()
        self.fig = fig
        self.result_name = result_name
        self.kind = kind
        self.map_ax = None
        self.selector = None
        self.canvas = FigureCanvasQTAgg(fig)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        if extra is not None:
            lay.addWidget(extra)
        if scrollable:
            # large multi-panel figures keep a readable size and can be scrolled
            w, h = fig.get_size_inches()
            self.canvas.setMinimumSize(int(w * fig.dpi), int(h * fig.dpi))
            area = QtWidgets.QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(self.canvas)
            lay.addWidget(area)
        else:
            lay.addWidget(self.canvas)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class ZeFirWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ZeFir – wind and back-trajectory analyses")
        self.resize(1400, 880)
        self.vars: dict = {}
        self.var_source: dict = {}
        self.results: dict = {}
        self.run_counter = 0
        self.traj_cache: dict = {}
        self.params: dict = {}          # key -> widget (saving/loading parameters)
        self.periods: list = []         # periods selected on the graph [(start, end), ...]
        self.period_view = None         # state of the period-selection graph
        self.explore_same_y = False     # Explore concentration: common Y scale for the box plots
        self._filter_error = ""
        self._map_notes = set()

        self.ctrl_tabs = QtWidgets.QTabWidget()
        self.ctrl_tabs.addTab(scroll(self._build_data_tab()), "Data")
        self.ctrl_tabs.addTab(scroll(self._build_filter_tab()), "Filters")
        self.ctrl_tabs.addTab(scroll(self._build_wind_tab()), "Wind")
        self.ctrl_tabs.addTab(scroll(self._build_traj_tab()), "Trajectories")
        self.ctrl_tabs.addTab(scroll(self._build_cluster_tab()), "Clusters")
        self.ctrl_tabs.addTab(scroll(self._build_results_tab()), "Results")
        self._update_weight_preview()
        self._filter_timer = QtCore.QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.timeout.connect(self._redraw_periods)
        self.ctrl_tabs.currentChanged.connect(lambda i: self.ensure_filter_graph() if i == 1 else None)
        for sig in (self.chk_period.toggled,
                    self.dt_start.dateTimeChanged, self.dt_end.dateTimeChanged,
                    self.ed_cmin.textChanged, self.ed_cmax.textChanged,
                    self.ed_emin.textChanged, self.ed_emax.textChanged,
                    self.cb_ext.currentTextChanged):
            sig.connect(self._filters_changed)
        self.cb_dates.currentTextChanged.connect(self._data_vars_changed)
        self.cb_conc.currentTextChanged.connect(self._data_vars_changed)

        self.logbox = QtWidgets.QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(5000)
        f = QtGui.QFont("Consolas")
        f.setStyleHint(QtGui.QFont.Monospace)
        f.setPointSize(9)
        self.logbox.setFont(f)

        left = QtWidgets.QSplitter(Qt.Vertical)
        left.addWidget(self.ctrl_tabs)
        left.addWidget(self.logbox)
        left.setStretchFactor(0, 4)
        left.setStretchFactor(1, 1)

        self.fig_tabs = QtWidgets.QTabWidget()
        self.fig_tabs.setTabsClosable(True)
        self.fig_tabs.tabCloseRequested.connect(self._close_fig_tab)
        self.fig_tabs.setMovable(True)

        split = QtWidgets.QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.fig_tabs)
        split.setSizes([600, 800])
        self.setCentralWidget(split)

        bar = self.menuBar()
        m = bar.addMenu("File")
        m.addAction("Load data…", self.on_load_files)
        m.addSeparator()
        m.addAction("Save parameters…", self.on_save_params)
        m.addAction("Load parameters…", self.on_load_params)
        m.addSeparator()
        m.addAction("Close all figures", self._close_all_figs)
        m.addAction("Quit", self.close)
        h = bar.addMenu("Help")
        h.addAction("About", lambda: QtWidgets.QMessageBox.information(
            self, "ZeFir", "ZeFir (Python) – port of ZeFir v4 (Igor Pro).\n"
                           "NWR, SWIM, pollution roses, PSCF, CWT, CF analyses."))
        self.statusBar().showMessage("Load a data file to start (Data tab).")
        self.log("ZeFir ready. " + ("Map backgrounds: cartopy." if plots._has_cartopy()
                                    else "cartopy not installed: maps without background (same results)."))

    # ------------------------------------------------------------------ utils
    def log(self, msg, echo=True):
        self.logbox.appendPlainText(str(msg))
        if echo:
            self.statusBar().showMessage(str(msg).splitlines()[0][:200], 8000)
        QtWidgets.QApplication.processEvents()

    def reg(self, key, widget):
        self.params[key] = widget
        return widget

    def show_figure(self, title, draw, result_name=None, kind=None, figsize=(8, 6.5), layout="constrained",
                    scrollable=False, extra=None, cmap_redraw=None):
        """Open a figure tab. ``cmap_redraw(fig, cmap_name)``: optional function redrawing the
        graph with another colour map (for graphs without a colour scale, e.g. roses)."""
        fig = Figure(figsize=figsize, layout=layout)
        tab = FigureTab(fig, result_name, kind, scrollable, extra)
        ret = draw(fig)
        if kind == "map":
            tab.map_ax = ret
        if extra is None and _color_mappables(fig):
            tab.style_bar = StyleBar(fig, tab.canvas)
            tab.layout().insertWidget(1, tab.style_bar)
        elif extra is None and cmap_redraw is not None:
            tab.style_bar = CmapBar(tab, cmap_redraw)
            tab.layout().insertWidget(1, tab.style_bar)
        tab.canvas.draw_idle()
        i = self.fig_tabs.addTab(tab, title)
        self.fig_tabs.setCurrentIndex(i)
        return tab

    def _close_fig_tab(self, i):
        w = self.fig_tabs.widget(i)
        self.fig_tabs.removeTab(i)
        if w is not None:
            w.deleteLater()

    def _close_all_figs(self):
        while self.fig_tabs.count():
            self._close_fig_tab(0)

    def next_run_name(self, label):
        self.run_counter += 1
        return f"Run{self.run_counter} – {label}"

    def add_result(self, name, kind, obj, meta=None):
        self.results[name] = {"kind": kind, "obj": obj, "meta": meta or {}}
        item = QtWidgets.QListWidgetItem(name)
        item.setData(Qt.UserRole, name)
        self.result_list.addItem(item)
        self.result_list.setCurrentItem(item)

    # ================================================================ Data
    def _build_data_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        btns = hrow(self._button("Load files…", self.on_load_files),
                    self._button("Clear", self.on_clear_vars), None)
        lay.addWidget(btns)
        self.var_table = QtWidgets.QTableWidget(0, 4)
        self.var_table.setHorizontalHeaderLabels(["Variable", "Points", "Type", "File"])
        self.var_table.horizontalHeader().setStretchLastSection(True)
        self.var_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.var_table.setMinimumHeight(170)
        lay.addWidget(self.var_table)

        form = QtWidgets.QFormLayout()
        self.cb_dates = self.reg("data.dates", QtWidgets.QComboBox())
        self.cb_conc = self.reg("data.conc", QtWidgets.QComboBox())
        self.cb_ext = self.reg("data.ext", QtWidgets.QComboBox())
        form.addRow("Dates", self.cb_dates)
        form.addRow("Concentration", self.cb_conc)
        form.addRow("External variable (filter)", self.cb_ext)
        lay.addWidget(group("Variables", form))
        note = QtWidgets.QLabel("Wind variables (speed, direction, σ) are chosen in the Wind tab.")
        note.setStyleSheet("color: gray")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.cb_dates.currentTextChanged.connect(self._dates_changed)

        lay.addWidget(hrow(self._button("Explore concentration", self.on_explore_var),
                           self._button("Check lengths", self.on_check_dims), None))
        lay.addStretch(1)
        return w

    def _button(self, text, slot):
        b = QtWidgets.QPushButton(text)
        b.clicked.connect(lambda *_: slot())
        return b

    @guarded
    def on_load_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Load data", "",
            "Data (*.itx *.csv *.txt *.tsv *.dat *.xlsx *.xls);;All files (*)")
        for p in paths:
            self.load_file(p)

    def load_file(self, path):
        data = load_table(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        for name, v in data.items():
            key = name if name not in self.vars else f"{name}_{stem}"
            self.vars[key] = v
            self.var_source[key] = os.path.basename(path)
        self.log(f"Loaded: {os.path.basename(path)} ({len(data)} variables)")
        self._refresh_vars()

    def on_clear_vars(self):
        self.vars.clear()
        self.var_source.clear()
        self._refresh_vars()

    def _refresh_vars(self):
        self.var_table.setRowCount(len(self.vars))
        for i, (k, v) in enumerate(self.vars.items()):
            typ = "dates" if isinstance(v, pd.DatetimeIndex) else (
                "dates (Igor s)" if is_date_like(v) else ("text" if np.asarray(v).dtype == object else "numeric"))
            for j, val in enumerate([k, str(len(v)), typ, self.var_source.get(k, "")]):
                self.var_table.setItem(i, j, QtWidgets.QTableWidgetItem(val))
        self.var_table.resizeColumnsToContents()
        dates = [k for k, v in self.vars.items() if is_date_like(v)]
        nums = [k for k, v in self.vars.items()
                if not isinstance(v, pd.DatetimeIndex) and np.asarray(v).dtype != object]
        guesses = {
            self.cb_dates: (dates, ["time", "date", "utc"]),
            self.cb_conc: (nums, []),
            self.cb_ws: (nums, ["ws", "speed"]),
            self.cb_wd: (nums, ["wd", "dir"]),
        }
        for cb, (items, hints) in guesses.items():
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(items)
            if cur in items:
                cb.setCurrentText(cur)
            else:
                for it in items:
                    if any(h in it.lower() for h in hints):
                        cb.setCurrentText(it)
                        break
            cb.blockSignals(False)
        for cb in (self.cb_ws_std, self.cb_wd_std, self.cb_ext):
            cur = cb.currentText()
            cb.clear()
            cb.addItems([NONE] + nums)
            cb.setCurrentText(cur if cur in nums else NONE)
        self._dates_changed()
        self._data_vars_changed()

    def _dates_changed(self, *_):
        name = self.cb_dates.currentText()
        if name and name in self.vars:
            d = as_dates(self.vars[name])
            d = d[~pd.isna(d)]
            if len(d):
                self.dt_start.setDateTime(ts_to_qdt(d.min()))
                self.dt_end.setDateTime(ts_to_qdt(d.max()))
            self._refresh_years(d)

    def get_var(self, cb, required=True, where="Data"):
        name = cb.currentText()
        if not name or name == NONE:
            if required:
                raise ValueError(f"Choose the variables in the {where} tab")
            return None
        return self.vars[name]

    def base_data(self):
        """Dates + concentration + pollutant name, with a length check."""
        dates = as_dates(self.get_var(self.cb_dates))
        conc = np.asarray(self.get_var(self.cb_conc), dtype=float)
        if len(dates) != len(conc):
            raise ValueError(f"Different lengths: dates ({len(dates)}) and concentration ({len(conc)})")
        return dates, conc, self.cb_conc.currentText()

    def var_dates(self, name):
        """Date column of the file a variable comes from (same length), or None."""
        src = self.var_source.get(name)
        v = self.vars[name]
        cands = [k for k, x in self.vars.items()
                 if k != name and self.var_source.get(k) == src and is_date_like(x) and len(x) == len(v)]
        if self.cb_dates.currentText() in cands:
            return self.cb_dates.currentText()
        return cands[0] if cands else None

    def aligned_var(self, cb, required=True, where="Data"):
        """Variable chosen in ``cb``, put on the concentration dates.

        If it comes from the same file as the dates, it is used as is. Otherwise it is
        matched by time (nearest date, within its own time step) using the date column
        of its own file. Returns (values or None, note about the alignment or "").
        """
        name = cb.currentText()
        v = self.get_var(cb, required=required, where=where)
        if v is None:
            return None, ""
        dname = self.cb_dates.currentText()
        dates = as_dates(self.get_var(self.cb_dates))
        v = np.asarray(v, dtype=float)
        if self.var_source.get(name) == self.var_source.get(dname) and len(v) == len(dates):
            return v, ""
        own = self.var_dates(name)
        if own is None:
            if len(v) == len(dates):
                return v, ""
            raise ValueError(f"'{name}' ({len(v)} points) does not have the same length as the dates "
                             f"({len(dates)}) and no date column was found in its file "
                             f"({self.var_source.get(name)}) to match them by time.")
        out = align_on_dates(as_dates(self.vars[own]), v, dates)
        n = int(np.isfinite(out).sum())
        return out, f"'{name}' matched by time using '{own}' ({n}/{len(dates)} dates found)"

    @guarded
    def on_check_dims(self):
        dates, conc, name = self.base_data()
        msg = [f"Dates: {len(dates)} points; {name}: {len(conc)} points"]
        for lab, cb in (("external", self.cb_ext), ("wind speed", self.cb_ws), ("wind direction", self.cb_wd),
                        ("σ speed", self.cb_ws_std), ("σ direction", self.cb_wd_std)):
            v = self.get_var(cb, required=False)
            if v is not None:
                try:
                    _, note = self.aligned_var(cb, required=False)
                    ok = note or "OK"
                except ValueError as e:
                    ok = f"PROBLEM: {e}"
                msg.append(f"{lab} ({cb.currentText()}): {len(v)} points – {ok}")
        m = self.filter_mask(dates, conc)
        msg.append(f"Points kept after filtering: {m.sum()} / {len(conc)}")
        self.log("\n".join(msg))

    @guarded
    def on_explore_var(self):
        dates, conc, name = self.base_data()
        chk = QtWidgets.QCheckBox("Same Y scale for all box plots")
        chk.setChecked(self.explore_same_y)
        bar = hrow(chk, None)
        bar.layout().setContentsMargins(6, 2, 6, 2)
        tab = self.show_figure(f"Explore {name}", lambda fig: explore.plot_overview(
            dates, conc, name, fig=fig, same_y=self.explore_same_y),
            figsize=(11, 10), layout=None, scrollable=True, extra=bar)

        def toggled(on):
            self.explore_same_y = bool(on)       # remembered for the next Explore window
            explore.set_same_y(tab.fig, on)
            tab.canvas.draw_idle()
        chk.toggled.connect(toggled)
        tab.same_y_check = chk

    # ================================================================ Filters
    def _build_filter_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        form = QtWidgets.QFormLayout()
        self.chk_period = self.reg("filter.use_period", QtWidgets.QCheckBox("Restrict the period"))
        self.dt_start = self.reg("filter.start", QtWidgets.QDateTimeEdit())
        self.dt_end = self.reg("filter.end", QtWidgets.QDateTimeEdit())
        for d in (self.dt_start, self.dt_end):
            d.setDisplayFormat("dd/MM/yyyy HH:mm")
            d.setCalendarPopup(True)
            d.setEnabled(False)
            self.chk_period.toggled.connect(d.setEnabled)
        form.addRow(self.chk_period)
        form.addRow("Start", self.dt_start)
        form.addRow("End", self.dt_end)
        self.ed_cmin = self.reg("filter.conc_min", opt_edit())
        self.ed_cmax = self.reg("filter.conc_max", opt_edit())
        form.addRow("Concentration min / max", hrow(self.ed_cmin, "to", self.ed_cmax, None))
        self.ed_emin = self.reg("filter.ext_min", opt_edit())
        self.ed_emax = self.reg("filter.ext_max", opt_edit())
        form.addRow("External variable min / max", hrow(self.ed_emin, "to", self.ed_emax, None))
        lay.addWidget(group("Filters applied to all analyses", form))
        note = QtWidgets.QLabel("Empty fields = no limit. The external variable is chosen in the Data tab.")
        note.setStyleSheet("color: gray")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addWidget(self._build_calendar_box())
        g = QtWidgets.QVBoxLayout()
        hint = QtWidgets.QLabel("The graph on the right shows the data kept by all the filters of this tab "
                                "in blue, and the excluded data in grey. To keep only some periods, drag "
                                "the mouse over the graph, then click \"Add period\" (several periods "
                                "can be added). No period = no restriction.")
        hint.setStyleSheet("color: gray")
        hint.setWordWrap(True)
        g.addWidget(hint)
        g.addWidget(hrow(self._button("Show filter graph", self.on_show_filter_graph), None))
        self.period_list = QtWidgets.QListWidget()
        self.period_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.period_list.setMaximumHeight(130)
        g.addWidget(self.period_list)
        self.lbl_periods = QtWidgets.QLabel("Load data in the Data tab.")
        self.lbl_periods.setWordWrap(True)
        g.addWidget(self.lbl_periods)
        g.addWidget(hrow(self._button("Remove selected", self.on_remove_periods),
                         self._button("Reset", self.on_reset_periods), None))
        lay.addWidget(group("Periods drawn on the graph", g))

        lay.addWidget(hrow(self._button("Number of points kept", self.on_check_dims), None))
        lay.addStretch(1)
        return w

    def _build_calendar_box(self):
        """Table of check boxes: years, months, seasons, days of the week, hours."""
        from .explore import MONTHS, WEEKDAYS
        self.cal_lists = {
            "years": checklist([], []),   # filled from the data
            "months": checklist(MONTHS, list(range(1, 13))),
            "seasons": checklist(["DJF", "MAM", "JJA", "SON"], ["DJF", "MAM", "JJA", "SON"]),
            "weekdays": checklist(WEEKDAYS, list(range(7))),
            "hours": checklist([f"{h:02d}h" for h in range(24)], list(range(24))),
        }
        self._years_override = None
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(4)
        titles = {"years": "Years", "months": "Months", "seasons": "Seasons", "weekdays": "Days",
                  "hours": "Hours"}
        for col, (key, lw) in enumerate(self.cal_lists.items()):
            t = QtWidgets.QLabel(f"<b>{titles[key]}</b>")
            grid.addWidget(t, 0, col)
            grid.addWidget(lw, 1, col)
            b_all = QtWidgets.QToolButton()
            b_all.setText("✔")
            b_all.setToolTip("Check all")
            b_all.clicked.connect(lambda *_, l=lw: set_checked(l, None))
            b_none = QtWidgets.QToolButton()
            b_none.setText("✘")
            b_none.setToolTip("Uncheck all")
            b_none.clicked.connect(lambda *_, l=lw: set_checked(l, []))
            for b in (b_all, b_none):
                b.setFixedWidth(26)
            grid.addWidget(hrow(b_all, b_none, None), 2, col)
            lw.itemChanged.connect(self._filters_changed)
        box = QtWidgets.QVBoxLayout()
        box.addLayout(grid)
        note = QtWidgets.QLabel("A point is kept if it matches a checked box in every column "
                                "(e.g. Dec–Feb, weekdays, 06h–09h).")
        note.setStyleSheet("color: gray")
        note.setWordWrap(True)
        box.addWidget(note)
        box.addWidget(hrow(self._button("Check all boxes", self.on_reset_calendar), None))
        return group("Calendar", box)

    def on_reset_calendar(self):
        for lw in self.cal_lists.values():
            set_checked(lw, None)

    def _refresh_years(self, dates):
        """Fill the Years column from the data (new years are checked)."""
        lw = self.cal_lists["years"]
        years = sorted({int(y) for y in pd.DatetimeIndex(dates).year.dropna()})
        old = {lw.item(i).data(Qt.UserRole): lw.item(i).checkState() for i in range(lw.count())}
        lw.blockSignals(True)
        lw.clear()
        for y in years:
            it = QtWidgets.QListWidgetItem(str(y))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            if self._years_override is not None:
                state = Qt.Checked if y in self._years_override else Qt.Unchecked
            else:
                state = old.get(y, Qt.Checked)
            it.setCheckState(state)
            it.setData(Qt.UserRole, y)
            lw.addItem(it)
        lw.blockSignals(False)
        self._years_override = None
        self._filters_changed()

    # ---------- periods drawn on a graph
    def ensure_filter_graph(self):
        """Show (or refresh) the filter graph. Called when the Filters tab is opened."""
        if not self.vars:
            return
        try:
            key = (self.cb_dates.currentText(), self.cb_conc.currentText())
            if self._period_view_alive() and self.period_view["key"] == key \
                    and len(self.period_view["conc"]) == len(self.vars.get(key[1], [])):
                self.fig_tabs.setCurrentWidget(self.period_view["tab"])
                self._redraw_periods()
                return
            if self._period_view_alive():
                self._close_fig_tab(self.fig_tabs.indexOf(self.period_view["tab"]))
            self._build_filter_graph()
        except Exception as e:
            self.log(f"Filter graph not shown: {e}")

    def on_show_filter_graph(self):
        """Button: (re)open the filter graph, e.g. after its tab was closed."""
        if not self.vars:
            QtWidgets.QMessageBox.information(self, "ZeFir", "Load data in the Data tab first.")
            return
        self.ensure_filter_graph()

    def _data_vars_changed(self, *_):
        """Dates or concentration changed: rebuild the filter graph if it is open."""
        if self._period_view_alive() or self.ctrl_tabs.currentIndex() == 1:
            self.ensure_filter_graph()

    def _build_filter_graph(self):
        dates, conc, name = self.base_data()
        x = mdates.date2num(dates.to_pydatetime())
        view = {"x": x, "conc": conc, "dates": dates, "pending": None, "patches": [],
                "key": (self.cb_dates.currentText(), self.cb_conc.currentText())}

        status = QtWidgets.QLabel("Drag the mouse over the graph to draw a period, then click \"Add period\".")
        bar = hrow(self._button("Add period", self.on_add_period),
                   self._button("Remove last", self.on_remove_last_period),
                   self._button("Reset", self.on_reset_periods), status, None)
        bar.layout().setContentsMargins(6, 2, 6, 2)
        view["status"] = status

        def draw(fig):
            ax = fig.add_subplot()
            view["grey"], = ax.plot(x, conc, color="0.7", lw=0.7, label="excluded")
            view["blue"], = ax.plot(x, conc, color="#1f5fbf", lw=0.8, label="kept")
            ax.xaxis_date()
            loc = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            ax.set_ylabel(name)
            ax.set_title(f"{name} – data kept by the filters")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(color="0.92")
            pad = 0.01 * (np.nanmax(x) - np.nanmin(x))
            ax.set_xlim(np.nanmin(x) - pad, np.nanmax(x) + pad)   # fixed limits: selectors/shading must not rescale
            view["ax"] = ax

            def onselect(xmin, xmax):
                if xmax - xmin <= 0:
                    return
                view["pending"] = (xmin, xmax)
                a, b = _num2ts(xmin), _num2ts(xmax)
                n = int(((dates >= a) & (dates <= b)).sum())
                status.setText(f"Pending: {a:%Y-%m-%d %H:%M} → {b:%Y-%m-%d %H:%M} ({n} points)")

            view["onselect"] = onselect
            self._new_span_selector(view)

        tab = self.show_figure(f"Filters – {name}", draw, figsize=(10, 4.5), extra=bar)
        view["tab"] = tab
        self.period_view = view
        self._redraw_periods()

    @staticmethod
    def _new_span_selector(view):
        """(Re)create the span selector: a fresh one after each added period, so drawing starts anew."""
        old = view.get("selector")
        if old is not None:
            old.set_visible(False)
            old.disconnect_events()
        view["selector"] = SpanSelector(view["ax"], view["onselect"], "horizontal", useblit=True,
                                        interactive=True, drag_from_anywhere=True,
                                        props=dict(facecolor="orange", alpha=0.3))

    def _period_view_alive(self):
        v = self.period_view
        return v is not None and self.fig_tabs.indexOf(v["tab"]) >= 0

    def on_add_period(self):
        v = self.period_view
        if not self._period_view_alive() or v["pending"] is None:
            QtWidgets.QMessageBox.information(self, "ZeFir", "First draw a period on the graph with the mouse.")
            return
        a, b = (_num2ts(t) for t in v["pending"])
        self.periods.append((a, b))
        self.periods.sort()
        v["pending"] = None
        self._new_span_selector(v)
        v["status"].setText("Period added. Draw another one if needed.")
        self.log(f"Period added: {a:%Y-%m-%d %H:%M} → {b:%Y-%m-%d %H:%M}")
        self._periods_changed()

    def on_remove_last_period(self):
        if self.periods:
            self.periods.pop()
            self._periods_changed()

    def on_remove_periods(self):
        rows = sorted((self.period_list.row(i) for i in self.period_list.selectedItems()), reverse=True)
        for r in rows:
            self.periods.pop(r)
        self._periods_changed()

    def on_reset_periods(self):
        self.periods.clear()
        if self._period_view_alive():
            self.period_view["pending"] = None
            self._new_span_selector(self.period_view)
        self.log("Periods reset: all data are used.")
        self._periods_changed()

    def _periods_changed(self):
        self.period_list.clear()
        for a, b in self.periods:
            self.period_list.addItem(f"{a:%Y-%m-%d %H:%M}  →  {b:%Y-%m-%d %H:%M}")
        self._redraw_periods()

    def _filter_keep(self):
        """Mask of the points kept by all the filters (None if it cannot be computed;
        the reason is kept in self._filter_error)."""
        self._filter_error = ""
        try:
            dates, conc, _ = self.base_data()
            return self.filter_mask(dates, conc)
        except Exception as e:
            self._filter_error = str(e)
            return None

    def _filters_changed(self, *_):
        """Any filter changed: update the count and the colours (short delay while typing)."""
        self._filter_timer.start(150)

    def _redraw_periods(self):
        keep_all = self._filter_keep()
        txt = f"{len(self.periods)} period(s). " if self.periods else "No period drawn. "
        if keep_all is not None:
            txt += f"Points kept by all filters: {int(keep_all.sum())} / {len(keep_all)}"
            try:
                if self.ed_emin.text() or self.ed_emax.text():
                    note = self.aligned_var(self.cb_ext, required=False)[1]
                    if note:
                        txt += f"\nExternal variable {note}."
            except Exception:
                pass
            self.lbl_periods.setStyleSheet("")
        elif self._filter_error and self.vars:
            txt = f"⚠ Filter not applied: {self._filter_error}"
            self.lbl_periods.setStyleSheet("color: #b00020")
        self.lbl_periods.setText(txt)
        if not self._period_view_alive():
            return
        v = self.period_view
        keep = keep_all if keep_all is not None and len(keep_all) == len(v["x"]) else np.ones(len(v["x"]), bool)
        v["blue"].set_ydata(np.where(keep, v["conc"], np.nan))
        v["grey"].set_ydata(np.where(keep, np.nan, v["conc"]))
        for p in v["patches"]:
            p.remove()
        v["patches"] = [v["ax"].axvspan(mdates.date2num(a), mdates.date2num(b), color="#1f5fbf",
                                        alpha=0.07, lw=0) for a, b in self.periods]
        v["tab"].canvas.draw_idle()

    def filters(self):
        f = {}
        if self.chk_period.isChecked():
            f["start"], f["end"] = qdt_to_ts(self.dt_start), qdt_to_ts(self.dt_end)
        f["conc_min"], f["conc_max"] = opt_float(self.ed_cmin), opt_float(self.ed_cmax)
        ext = None
        if self.ed_emin.text() or self.ed_emax.text():
            ext, _ = self.aligned_var(self.cb_ext, required=False)
        if ext is not None:
            f["ext"], f["ext_min"], f["ext_max"] = ext, opt_float(self.ed_emin), opt_float(self.ed_emax)
        if self.periods:
            f["periods"] = list(self.periods)
        for key, lw in self.cal_lists.items():
            f[key] = checked_values(lw) if lw.count() else None
        return {k: v for k, v in f.items() if v is not None}

    def seasons(self):
        """Seasons to run separately: always one combined analysis (the Calendar table
        restricts the seasons)."""
        return ["all"]

    def filter_mask(self, dates, conc):
        from .filters import data_mask
        return data_mask(dates, conc, **self.filters())

    # ================================================================ Wind
    def _build_wind_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        form = QtWidgets.QFormLayout()
        self.cb_ws = self.reg("wind.ws", QtWidgets.QComboBox())
        self.cb_ws_unit = self.reg("wind.ws_unit", combo(["km/h", "m/s"]))
        self.cb_wd = self.reg("wind.wd", QtWidgets.QComboBox())
        form.addRow("Wind speed", hrow(self.cb_ws, self.cb_ws_unit))
        form.addRow("Wind direction (°)", self.cb_wd)
        lay.addWidget(group("Wind data", form))

        form = QtWidgets.QFormLayout()
        self.cb_ws_std = self.reg("wind.ws_std", QtWidgets.QComboBox())
        self.cb_wd_std = self.reg("wind.wd_std", QtWidgets.QComboBox())
        form.addRow("σ wind speed (SWIM)", self.cb_ws_std)
        form.addRow("σ wind direction (°)", self.cb_wd_std)
        self.grp_std = group("Wind variability (SWIM, SWIM-2)", form)
        lay.addWidget(self.grp_std)

        form = QtWidgets.QFormLayout()
        self.cb_wmethod = self.reg("wind.method", combo(
            ["NWR", "SWIM", "SWIM-2", "Pollution rose", "Openair (R)"], "NWR"))
        form.addRow("Method", self.cb_wmethod)
        lay.addWidget(group("Analysis", form))

        g = QtWidgets.QFormLayout()
        self.sp_ares = self.reg("wind.angular_res", dspin(5, 0.5, 90, 1, 1, " °"))
        self.sp_rres = self.reg("wind.radial_res", dspin(0.5, 0.01, 50, 2, 0.1))
        self.sp_vmax = self.reg("wind.max_speed", dspin(30, 1, 500, 1, 1))
        self.sp_k1 = self.reg("wind.k1", dspin(10, 0.1, 180, 2, 0.5, " °"))
        self.sp_k2 = self.reg("wind.k2", dspin(3, 0.01, 100, 2, 0.1))
        self.sp_wsmin = self.reg("wind.ws_min", dspin(0, 0, 100, 2, 0.1))
        g.addRow("Angular resolution", self.sp_ares)
        g.addRow("Radial resolution (km/h)", self.sp_rres)
        g.addRow("Max wind speed (km/h)", self.sp_vmax)
        g.addRow("K1 (direction smoothing)", self.sp_k1)
        g.addRow("K2 (speed smoothing)", hrow(self.sp_k2, self._button("Suggest K1/K2", self.on_suggest), None))
        g.addRow("Min wind speed (input unit)", self.sp_wsmin)
        self.grp_nwr = group("NWR / SWIM / SWIM-2", g)
        lay.addWidget(self.grp_nwr)

        g = QtWidgets.QFormLayout()
        self.sp_rose_a = self.reg("rose.angle_bin", dspin(30, 1, 90, 0, 5, " °"))
        self.sp_rose_c = self.reg("rose.conc_bin", dspin(1, 0.001, 1e6, 3, 0.5))
        self.sp_rose_max = self.reg("rose.max_conc", dspin(10, 0.001, 1e6, 3, 1))
        g.addRow("Sector width", self.sp_rose_a)
        g.addRow("Concentration class width", self.sp_rose_c)
        g.addRow("Max concentration", self.sp_rose_max)
        self.grp_rose = group("Pollution rose", g)
        lay.addWidget(self.grp_rose)

        g = QtWidgets.QFormLayout()
        self.ed_rscript = self.reg("openair.rscript", QtWidgets.QLineEdit("Rscript"))
        g.addRow("Rscript", hrow(self.ed_rscript, self._button("…", self.on_browse_rscript)))
        self.cb_oa_stat = self.reg("openair.statistic", combo(
            ["mean", "median", "max", "frequency", "stdev", "weighted.mean", "cpf"], "mean"))
        self.cb_oa_res = self.reg("openair.resolution", combo(["fine", "normal"], "fine"))
        self.sp_oa_k = self.reg("openair.k", ispin(100, 5, 1000))
        self.sp_oa_lim = self.reg("openair.limits", dspin(20, 0, 1e6, 2, 1))
        self.sp_oa_pct = self.reg("openair.percentile", dspin(0, 0, 100, 0, 5))
        g.addRow("Statistic", self.cb_oa_stat)
        g.addRow("Resolution", self.cb_oa_res)
        g.addRow("k (GAM smoothing)", self.sp_oa_k)
        g.addRow("Colour scale limit", self.sp_oa_lim)
        g.addRow("Percentile (cpf)", self.sp_oa_pct)
        self.grp_oa = group("Openair (requires R and the openair package)", g)
        lay.addWidget(self.grp_oa)

        g = QtWidgets.QVBoxLayout()
        self.chk_w_conc = self.reg("wind.show_conc", QtWidgets.QCheckBox("Polar – concentration"))
        self.chk_w_jp = self.reg("wind.show_jp", QtWidgets.QCheckBox("Polar – joint probability"))
        self.chk_w_rect = self.reg("wind.show_rect", QtWidgets.QCheckBox("Rectangular"))
        self.chk_w_conc.setChecked(True)
        for c in (self.chk_w_conc, self.chk_w_jp, self.chk_w_rect):
            g.addWidget(c)
        self.grp_wdisp = group("Plots", g)
        lay.addWidget(self.grp_wdisp)

        run = self._button("▶  Run wind analysis", self.on_run_wind)
        run.setMinimumHeight(34)
        run.setStyleSheet("font-weight: bold")
        lay.addWidget(run)
        lay.addStretch(1)
        self.cb_wmethod.currentTextChanged.connect(self._wind_method_changed)
        self._wind_method_changed(self.cb_wmethod.currentText())
        return w

    def _wind_method_changed(self, m):
        self.grp_nwr.setVisible(m in ("NWR", "SWIM", "SWIM-2"))
        self.sp_k1.setEnabled(m != "SWIM")
        self.sp_k2.setEnabled(m != "SWIM")
        self.grp_rose.setVisible(m == "Pollution rose")
        self.grp_std.setVisible(m in ("SWIM", "SWIM-2"))
        self.cb_ws_std.setEnabled(m == "SWIM")
        self.grp_oa.setVisible(m.startswith("Openair"))
        self.grp_wdisp.setVisible(m in ("NWR", "SWIM", "SWIM-2"))

    def on_browse_rscript(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Rscript", "", "Rscript (Rscript*);;All files (*)")
        if p:
            self.ed_rscript.setText(p)

    def wind_data(self):
        dates, conc, name = self.base_data()
        ws, n1 = self.aligned_var(self.cb_ws, where="Wind")
        wd, n2 = self.aligned_var(self.cb_wd, where="Wind")
        for note in (n1, n2):
            if note:
                self.log(note)
        return dates, conc, ws, wd, name

    @guarded
    def on_suggest(self):
        dates, conc, ws, wd, _ = self.wind_data()
        d = wind.prepare_wind_data(dates, conc, ws, wd, ws_unit="km/h", ws_min=self.sp_wsmin.value(),
                                   **self.filters())
        k1, k2 = wind.suggest_smoothing(d["wd"], d["ws"])
        self.sp_k1.setValue(k1)
        self.sp_k2.setValue(k2)
        self.log(f"Suggested smoothing: K1 = {k1:g}°, K2 = {k2:g}")

    @guarded
    def on_run_wind(self):
        dates, conc, ws, wd, name = self.wind_data()
        method = self.cb_wmethod.currentText()
        common = dict(ws_unit=self.cb_ws_unit.currentText(), ws_min=self.sp_wsmin.value(), **self.filters())
        grid = dict(angular_res=self.sp_ares.value(), radial_res=self.sp_rres.value(),
                    max_speed=self.sp_vmax.value())
        for season in self.seasons():
            label = f"{method} {name}" + ("" if season == "all" else f" {season}")
            if method == "Pollution rose":
                r = wind.pollution_rose(dates, conc, wd, angle_bin=self.sp_rose_a.value(),
                                        conc_bin=self.sp_rose_c.value(), max_conc=self.sp_rose_max.value(),
                                        season=season, pollutant=name, **self.filters())
                run = self.next_run_name(label)
                self.add_result(run, "rose", r)
                rose_draw = (lambda fig, cmap="Spectral_r", r=r, t=run: plots.plot_rose(
                    r, ax=fig.add_subplot(projection="polar"), title=t, cmap=cmap))
                self.show_figure(run, rose_draw, run, cmap_redraw=rose_draw)
                self.log(f"{run}: {r.n_points} points")
                continue
            if method.startswith("Openair"):
                df = wind.openair_polarplot(dates, conc, ws, wd, rscript=self.ed_rscript.text(),
                                            resolution=self.cb_oa_res.currentText(),
                                            statistic=self.cb_oa_stat.currentText(), k=self.sp_oa_k.value(),
                                            limits=self.sp_oa_lim.value(), percentile=self.sp_oa_pct.value(),
                                            season=season, **common)
                run = self.next_run_name(label)
                self.add_result(run, "openair", df)
                self.show_figure(run, lambda fig, df=df, t=run: plots.plot_openair(
                    df, ax=fig.add_subplot(projection="polar"), title=t), run)
                continue
            if method == "NWR":
                r = wind.nwr(dates, conc, ws, wd, k1=self.sp_k1.value(), k2=self.sp_k2.value(),
                             season=season, pollutant=name, **grid, **common)
            elif method == "SWIM-2":
                wd_std = self.aligned_var(self.cb_wd_std, where="Wind")[0]
                r = wind.swim2(dates, conc, ws, wd, wd_std, k1=self.sp_k1.value(), k2=self.sp_k2.value(),
                               season=season, pollutant=name, **grid, **common)
            else:
                ws_std, wd_std = (self.aligned_var(self.cb_ws_std, where="Wind")[0],
                                  self.aligned_var(self.cb_wd_std, where="Wind")[0])
                r = wind.swim(dates, conc, ws, wd, ws_std, wd_std, season=season, pollutant=name,
                              **grid, **common)
            run = self.next_run_name(label)
            r.params = {k: v for k, v in r.params.items() if k != "ext"}
            self.add_result(run, "wind", r)
            self.log(f"{run}: {r.n_points} points" + (f", K1 = {self.sp_k1.value():g}°, K2 = {self.sp_k2.value():g}"
                                                       if method != "SWIM" else ""))
            self.show_wind(run)

    def show_wind(self, run):
        r = self.results[run]["obj"]
        if self.chk_w_conc.isChecked():
            self.show_figure(run, lambda fig: plots.plot_wind_polar(
                r, "conc", ax=fig.add_subplot(projection="polar"), title=run), run)
        if self.chk_w_jp.isChecked():
            self.show_figure(run + " (jp)", lambda fig: plots.plot_wind_polar(
                r, "jp", ax=fig.add_subplot(projection="polar"), title=run + " – joint probability"), run)
        if self.chk_w_rect.isChecked():
            self.show_figure(run + " (rect)", lambda fig: plots.plot_wind_rect(r, ax=fig.add_subplot(), title=run),
                             run, figsize=(9, 5))

    # ================================================================ Trajectories
    def _build_traj_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        g = QtWidgets.QFormLayout()
        self.ed_tfolder = self.reg("traj.folder", QtWidgets.QLineEdit())
        g.addRow("Folder", hrow(self.ed_tfolder, self._button("…", self.on_browse_traj)))
        self.ed_tprefix = self.reg("traj.prefix", QtWidgets.QLineEdit())
        self.ed_text = self.reg("traj.ext", QtWidgets.QLineEdit())
        self.ed_text.setMaximumWidth(70)
        g.addRow("Prefix / extension", hrow(self.ed_tprefix, self.ed_text))
        hint = QtWidgets.QLabel("Files named prefix + yymmddhh + extension (e.g. trajDundee14090100).")
        hint.setStyleSheet("color: gray")
        hint.setWordWrap(True)
        g.addRow(hint)
        lay.addWidget(group("HYSPLIT files", g))

        g = QtWidgets.QFormLayout()
        self.cb_tmethod = self.reg("traj.method", combo(["PSCF", "CWT", "CF"], "PSCF"))
        g.addRow("Method", self.cb_tmethod)
        self.cb_thr = self.reg("traj.threshold_mode", combo(["percentile", "manual"], "percentile"))
        self.sp_thr = self.reg("traj.threshold", dspin(75, 0, 1e6, 2, 5))
        g.addRow("PSCF threshold", hrow(self.cb_thr, self.sp_thr))
        self.sp_cell = self.reg("traj.cell", dspin(0.5, 0.05, 10, 2, 0.25, " °"))
        g.addRow("Cell size", self.sp_cell)
        self.sp_lon0 = self.reg("traj.lon_min", dspin(-30, -180, 360, 1, 5))
        self.sp_lon1 = self.reg("traj.lon_max", dspin(40, -180, 360, 1, 5))
        self.sp_lat0 = self.reg("traj.lat_min", dspin(30, -90, 90, 1, 5))
        self.sp_lat1 = self.reg("traj.lat_max", dspin(75, -90, 90, 1, 5))
        g.addRow("Longitudes", hrow(self.sp_lon0, "→", self.sp_lon1))
        g.addRow("Latitudes", hrow(self.sp_lat0, "→", self.sp_lat1))
        g.addRow("", hrow(self._button("Auto zone", self.on_auto_zone), None))
        self.ed_enlarge = self.reg("traj.enlarge", QtWidgets.QLineEdit())
        self.ed_enlarge.setPlaceholderText("e.g. -1, 0, 1 (hours) – empty = off")
        g.addRow("Enlarge", self.ed_enlarge)
        lay.addWidget(group("Analysis", g))

        g = QtWidgets.QFormLayout()
        self.chk_rain = self.reg("cut.rain", QtWidgets.QCheckBox("Rain >"))
        self.sp_rain = self.reg("cut.rain_thr", dspin(1, 0, 1000, 2, 0.5, " mm/h"))
        self.chk_alt = self.reg("cut.alt", QtWidgets.QCheckBox("Altitude >"))
        self.sp_alt = self.reg("cut.alt_thr", dspin(2000, 0, 20000, 0, 100, " m"))
        self.chk_pbl = self.reg("cut.pbl", QtWidgets.QCheckBox("Skip if arrival height is above the boundary layer"))
        self.sp_maxdur = self.reg("cut.max_duration", ispin(0, 0, 10000))
        g.addRow(hrow(self.chk_rain, self.sp_rain, None))
        g.addRow(hrow(self.chk_alt, self.sp_alt, None))
        g.addRow(self.chk_pbl)
        g.addRow("Max duration (points, 0 = all)", self.sp_maxdur)
        lay.addWidget(group("Cut-offs", g))

        g = QtWidgets.QFormLayout()
        self.chk_disp = self.reg("disp.on", QtWidgets.QCheckBox("Spread each endpoint (Gaussian resampling)"))
        g.addRow(self.chk_disp)
        self.sp_disp = self.reg("disp.rate", dspin(0.025, 0.0001, 1, 4, 0.005, " °/h"))
        self.sp_disp.setToolTip("Standard deviation of the Gaussian = rate × hours since arrival (degrees, "
                                "in latitude and in longitude)")
        g.addRow("σ growth rate", self.sp_disp)
        self.sp_disp_n = self.reg("disp.samples", ispin(100, 5, 10000))
        g.addRow("Samples per endpoint", self.sp_disp_n)
        self.ed_disp_seed = self.reg("disp.seed", QtWidgets.QLineEdit())
        self.ed_disp_seed.setPlaceholderText("random")
        self.ed_disp_seed.setValidator(QtGui.QIntValidator(0, 2 ** 31 - 1))
        self.ed_disp_seed.setMaximumWidth(120)
        self.ed_disp_seed.setToolTip("Same seed = same random draw (reproducible run). "
                                     "The seed of each run is written in the log.")
        g.addRow("Random seed", self.ed_disp_seed)
        self.chk_disp_iso = self.reg("disp.isotropic", QtWidgets.QCheckBox(
            "Same spread in km in all directions (σ longitude = σ / cos(latitude))"))
        self.chk_disp_iso.setToolTip("Unticked: same σ in degrees of latitude and longitude, as in ZeFir for Igor")
        g.addRow(self.chk_disp_iso)
        dnote = QtWidgets.QLabel("Accounts for the growing uncertainty of the trajectory: each endpoint is "
                                 "replaced by random positions around it, σ = rate × hours since arrival.")
        dnote.setStyleSheet("color: gray")
        dnote.setWordWrap(True)
        g.addRow(dnote)
        for wd in (self.sp_disp, self.sp_disp_n, self.ed_disp_seed, self.chk_disp_iso):
            wd.setEnabled(False)
            self.chk_disp.toggled.connect(wd.setEnabled)
        lay.addWidget(group("Dispersion along the trajectory", g))

        g = QtWidgets.QFormLayout()
        self.cb_weight = self.reg("weight.kind", combo(["none", "discrete", "sigmoidal"], "none"))
        g.addRow("Weighting", self.cb_weight)
        self.ed_wcoefs = self.reg("weight.coefs", QtWidgets.QLineEdit("1, 0.725, 0.475, 0.175"))
        self.ed_wlims = self.reg("weight.limits", QtWidgets.QLineEdit("0.85, 0.6, 0.35"))
        g.addRow("Coefficients (discrete)", self.ed_wcoefs)
        g.addRow("Limits × max log(n+1)", self.ed_wlims)
        self.sp_sa = self.reg("weight.a", dspin(10, -1000, 1000, 2, 1))
        self.sp_sb = self.reg("weight.b", dspin(0.5, -10, 10, 2, 0.05))
        self.sp_sc = self.reg("weight.c", dspin(0, -10, 10, 2, 0.05))
        g.addRow("Sigmoid a, b, c", hrow(self.sp_sa, self.sp_sb, self.sp_sc))
        self.w_form = g
        sig_note = QtWidgets.QLabel("Sigmoid: W = (1 / (1 + exp(−a·(x − b))) + c) / (1 + c), "
                                    "x = log10(n+1) / max")
        sig_note.setStyleSheet("color: gray")
        sig_note.setWordWrap(True)
        g.addRow(sig_note)
        self.w_sig_note = sig_note
        self.w_fig = Figure(figsize=(4.2, 2.3), layout="constrained")
        self.w_canvas = FigureCanvasQTAgg(self.w_fig)
        self.w_canvas.setFixedHeight(260)
        self.w_canvas.setMinimumWidth(200)
        g.addRow(self.w_canvas)
        self.lbl_w_hist = QtWidgets.QLabel("Grey histogram: cells of the last trajectory result.")
        self.lbl_w_hist.setStyleSheet("color: gray")
        self.lbl_w_hist.setWordWrap(True)
        g.addRow(self.lbl_w_hist)
        for sig in (self.cb_weight.currentTextChanged, self.ed_wcoefs.textChanged, self.ed_wlims.textChanged,
                    self.sp_sa.valueChanged, self.sp_sb.valueChanged, self.sp_sc.valueChanged):
            sig.connect(self._update_weight_preview)
        self.sp_smooth = self.reg("traj.smooth", ispin(0, 0, 50))
        g.addRow("Smoothing (passes)", self.sp_smooth)
        lay.addWidget(group("Weighting and smoothing", g))

        g = QtWidgets.QVBoxLayout()
        self.chk_t_map = self.reg("traj.show_map", QtWidgets.QCheckBox("Result map"))
        self.chk_t_dens = self.reg("traj.show_density", QtWidgets.QCheckBox("Trajectory density"))
        self.chk_t_stat = self.reg("traj.show_stats", QtWidgets.QCheckBox("Cut-off statistics"))
        self.chk_t_map.setChecked(True)
        for c in (self.chk_t_map, self.chk_t_dens, self.chk_t_stat):
            g.addWidget(c)
        self.cb_proj = self.reg("traj.projection", combo(plots.PROJECTIONS, "Equirectangular"))
        g.addWidget(hrow("Map projection", self.cb_proj, None))
        pnote = QtWidgets.QLabel("Used for all new maps (results, density, comparisons, trajectories). "
                                 "\"(site)\" projections are centred on the receptor site. "
                                 "To redraw an existing result: Results tab > Show.")
        if not plots._has_cartopy():
            self.cb_proj.setEnabled(False)
            pnote.setText("Map projections need the cartopy library (equirectangular maps without it).")
        pnote.setStyleSheet("color: gray")
        pnote.setWordWrap(True)
        g.addWidget(pnote)
        lay.addWidget(group("Plots", g))
        lay.addWidget(self._build_map_background_box())

        run = self._button("▶  Run trajectory analysis", self.on_run_traj)
        run.setMinimumHeight(34)
        run.setStyleSheet("font-weight: bold")
        lay.addWidget(run)
        self.cb_colorby = self.reg("traj.color_by", combo(["concentration", "date", "height"], "concentration"))
        lay.addWidget(hrow(self._button("Explore trajectories", self.on_explore_traj), "coloured by",
                           self.cb_colorby, None))
        lay.addStretch(1)
        self.cb_thr.currentTextChanged.connect(
            lambda t: (self.sp_thr.setSuffix(" %" if t == "percentile" else ""),
                       self.sp_thr.setValue(75 if t == "percentile" else self.sp_thr.value())))
        self.cb_tmethod.currentTextChanged.connect(lambda m: (self.cb_thr.setEnabled(m == "PSCF"),
                                                              self.sp_thr.setEnabled(m == "PSCF")))
        self.sp_thr.setSuffix(" %")
        return w

    def on_browse_traj(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Trajectory folder", self.ed_tfolder.text())
        if not d:
            return
        self.ed_tfolder.setText(d)
        if not self.ed_tprefix.text():
            files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
            for f in files:
                stem, ext = os.path.splitext(f)
                if len(stem) > 8 and stem[-8:].isdigit():
                    self.ed_tprefix.setText(stem[:-8])
                    self.ed_text.setText(ext)
                    self.log(f"Prefix detected: {stem[:-8]}  ({len(files)} files)")
                    break

    def _update_weight_preview(self, *_):
        """Redraw the weighting-function graph (and enable only the relevant fields)."""
        k = self.cb_weight.currentText()
        # fields (and their labels) of the other weighting types are greyed out
        rows = [(self.ed_wcoefs, k == "discrete"), (self.ed_wlims, k == "discrete")]
        rows += [(self.sp_sa, k == "sigmoidal"), (self.sp_sb, k == "sigmoidal"), (self.sp_sc, k == "sigmoidal")]
        for wd, on in rows:
            wd.setEnabled(on)
            parent_row = wd.parentWidget() if wd in (self.sp_sa, self.sp_sb, self.sp_sc) else wd
            lab = self.w_form.labelForField(parent_row)
            if lab is not None:
                lab.setEnabled(on)
        self.w_sig_note.setEnabled(k == "sigmoidal")
        self.w_sig_note.setStyleSheet("color: gray" if k == "sigmoidal" else "color: #c4c4c4")
        self.w_fig.clear()
        ax = self.w_fig.add_subplot()
        last = next((v["obj"] for v in reversed(list(self.results.values())) if v["kind"] == "traj"), None)
        try:
            plots.plot_weighting(self.weighting(), ax=ax, log_n=None if last is None else last.traj_density)
        except Exception as e:
            ax.text(0.5, 0.5, f"Invalid parameters:\n{e}", ha="center", va="center", color="#b00020",
                    fontsize=8, transform=ax.transAxes, wrap=True)
            ax.set_axis_off()
        self.lbl_w_hist.setVisible(last is not None)
        self.w_canvas.draw_idle()

    def weighting(self):
        k = self.cb_weight.currentText()
        if k == "none":
            return None
        if k == "discrete":
            coefs = tuple(float(x) for x in self.ed_wcoefs.text().replace(";", ",").split(","))
            lims = tuple(float(x) for x in self.ed_wlims.text().replace(";", ",").split(","))
            if len(coefs) != 4 or len(lims) != 3:
                raise ValueError("Discrete weighting: 4 coefficients and 3 limits expected")
            return traj.Weighting("discrete", coefs=coefs, limits=lims)
        return traj.Weighting("sigmoidal", sig_a=self.sp_sa.value(), sig_b=self.sp_sb.value(),
                              sig_c=self.sp_sc.value())

    def cutoff(self):
        return traj.CutOff(rain=self.chk_rain.isChecked(), rain_threshold=self.sp_rain.value(),
                           altitude=self.chk_alt.isChecked(), altitude_threshold=self.sp_alt.value(),
                           pbl=self.chk_pbl.isChecked(), max_duration=self.sp_maxdur.value())

    def traj_files(self):
        folder, prefix = self.ed_tfolder.text().strip(), self.ed_tprefix.text().strip()
        if not folder or not os.path.isdir(folder):
            raise ValueError("Choose the trajectory folder")
        if not prefix:
            raise ValueError("Enter the prefix of the trajectory files")
        return folder, prefix, self.ed_text.text().strip()

    def zone(self):
        z = (self.sp_lon0.value(), self.sp_lon1.value(), self.sp_lat0.value(), self.sp_lat1.value())
        if z[0] >= z[1] or z[2] >= z[3]:
            raise ValueError("Invalid zone: min must be < max")
        return z

    def enlarge(self):
        t = self.ed_enlarge.text().strip()
        return [float(x) for x in t.replace(";", ",").split(",")] if t else None

    def filtered_trajs(self):
        dates, conc, name = self.base_data()
        from .filters import data_mask
        m = data_mask(dates, conc, **self.filters())
        folder, prefix, ext = self.traj_files()
        self.log(f"Reading trajectories ({m.sum()} dates)…")
        trajs = traj.load_trajectories(dates[m], folder, prefix, ext, cache=self.traj_cache)
        return dates[m], conc[m], trajs, name

    @guarded
    def on_auto_zone(self):
        _, _, trajs, _ = self.filtered_trajs()
        trajs = [t for t in trajs if t is not None]
        if not trajs:
            raise ValueError("No trajectory found: check folder, prefix and dates")
        lon = np.concatenate([t.lon for t in trajs])
        lat = np.concatenate([t.lat for t in trajs])
        self.sp_lon0.setValue(np.floor(lon.min() / 5) * 5)
        self.sp_lon1.setValue(np.ceil(lon.max() / 5) * 5)
        self.sp_lat0.setValue(max(-90, np.floor(lat.min() / 5) * 5))
        self.sp_lat1.setValue(min(90, np.ceil(lat.max() / 5) * 5))
        self.log(f"Zone: {self.zone()} ({len(trajs)} trajectories)")

    @guarded
    def on_run_traj(self):
        dates, conc, name = self.base_data()
        folder, prefix, ext = self.traj_files()
        method = self.cb_tmethod.currentText()
        thr_mode = "percentile" if self.cb_thr.currentText() == "percentile" else "manual"
        for season in self.seasons():
            label = f"{method} {name}" + ("" if season == "all" else f" {season}")
            if self.chk_disp.isChecked():
                label += f" (disp. {self.sp_disp.value():g})"
            self.log(f"{label}: computing…")
            r = traj.traj_analysis(
                dates, conc, folder, prefix, method=method, ext=ext, threshold_mode=thr_mode,
                percentile=self.sp_thr.value(), c_crit=self.sp_thr.value() if thr_mode == "manual" else None,
                cell_size=self.sp_cell.value(), zone=self.zone(), cutoff=self.cutoff(),
                weighting=self.weighting(), smooth=self.sp_smooth.value(), enlarge_hours=self.enlarge(),
                cache=self.traj_cache, pollutant=name, season=season,
                dispersion=self.sp_disp.value() if self.chk_disp.isChecked() else 0.0,
                dispersion_samples=self.sp_disp_n.value(),
                dispersion_seed=int(self.ed_disp_seed.text()) if self.ed_disp_seed.text() else None,
                dispersion_isotropic=self.chk_disp_iso.isChecked(),
                **self.filters())
            run = self.next_run_name(label)
            self.add_result(run, "traj", r)
            f = r.flags
            n_ok = (~f["missing"]).sum()
            msg = f"{run}: {n_ok}/{len(f)} trajectories found"
            if n_ok == 0:
                msg += " – NONE: check the folder, the prefix and the dates"
            if r.c_crit is not None:
                msg += f", C_crit = {r.c_crit:.4g}"
            if r.params.get("dispersion"):
                msg += (f"; dispersion {r.params['dispersion']:g} °/h, {r.params['dispersion_samples']} "
                        f"samples per endpoint, seed {r.params['dispersion_seed']}"
                        + (", same spread in km" if r.params.get("dispersion_isotropic") else ""))
            msg += (f"; cut by rain {f['rain'].sum()}, by altitude {f['altitude'].sum()}, "
                    f"skipped (PBL) {f['pbl'].sum()}")
            self.log(msg)
            self.show_traj(run)
        self._update_weight_preview()

    def _build_map_background_box(self):
        g = QtWidgets.QFormLayout()
        self.cb_borders = self.reg("map.borders", QtWidgets.QComboBox())
        for code, label in basemaps.border_choices():
            self.cb_borders.addItem(label, code)
        self.cb_borders.setToolTip("Country borders. Points of view follow each country's de jure borders "
                                   "(Natural Earth, 1:10m, downloaded on first use).")
        g.addRow("Country borders", self.cb_borders)
        self.chk_coast = self.reg("map.coastlines", QtWidgets.QCheckBox("Coastlines"))
        self.chk_coast.setChecked(True)
        self.chk_states = self.reg("map.states", QtWidgets.QCheckBox("States / provinces"))
        self.chk_states.setToolTip("Natural Earth admin-1 lines at 1:50m (USA, Canada, Australia, Brazil…); "
                                   "offline: the Americas and Australia.")
        g.addRow(hrow(self.chk_coast, self.chk_states, None))
        self.chk_china = self.reg("map.china", QtWidgets.QCheckBox("China – official national and provincial "
                                                                    "boundaries (cnmaps)"))
        if not basemaps.cnmaps_available():
            self.chk_china.setEnabled(False)
            self.chk_china.setToolTip("Needs the cnmaps package: pip install cnmaps (with cartopy)")
        g.addRow(self.chk_china)
        self.map_files = QtWidgets.QListWidget()
        self.map_files.setMaximumHeight(70)
        self.map_files.setToolTip("Your own boundary files, drawn on top of the maps")
        g.addRow("Extra layers", self.map_files)
        g.addRow("", hrow(self._button("Add file…", self.on_add_map_file),
                          self._button("Remove", self.on_remove_map_file), None))
        note = QtWidgets.QLabel("Shapefiles (.shp) or GeoJSON in longitude/latitude (WGS84). Applies to new "
                                "maps; Results > Show redraws a result.")
        note.setStyleSheet("color: gray")
        note.setWordWrap(True)
        g.addRow(note)
        return group("Map background", g)

    def on_add_map_file(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Boundary files", "", "Shapefile or GeoJSON (*.shp *.geojson *.json);;All files (*)")
        for p in paths:
            try:
                n = len(basemaps.read_lines_file(p))
                self.map_files.addItem(p)
                self.log(f"Map layer added: {os.path.basename(p)} ({n} lines)")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "ZeFir", f"{os.path.basename(p)}: {e}")

    def on_remove_map_file(self):
        for it in self.map_files.selectedItems():
            self.map_files.takeItem(self.map_files.row(it))

    def map_style(self) -> basemaps.MapStyle:
        return basemaps.MapStyle(
            borders=self.cb_borders.currentData() or "naturalearth",
            coastlines=self.chk_coast.isChecked(), states=self.chk_states.isChecked(),
            china=self.chk_china.isChecked() and self.chk_china.isEnabled(),
            extra_files=[self.map_files.item(i).text() for i in range(self.map_files.count())])

    def projection(self):
        return self.cb_proj.currentText() if plots._has_cartopy() else "Equirectangular"

    def map_ax(self, fig, extent, center=None, subplot=111):
        """New map axes in the projection and with the background chosen in the Trajectories tab."""
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ax = plots.new_map_axes(fig, extent, projection=self.projection(), center=center,
                                    style=self.map_style(), subplot=subplot)
        for w in caught:
            msg = str(w.message)
            if not msg.startswith("Downloading") and msg not in self._map_notes:
                self._map_notes.add(msg)        # each note is logged once per session
                self.log(f"Map: {msg}")
        return ax

    def map_size(self, extent, center=None):
        return map_figsize(extent, projection=self.projection(), center=center)

    @staticmethod
    def _site(r):
        return r.site[0] if isinstance(r.site, list) else r.site

    def show_traj(self, run, which=None):
        r = self.results[run]["obj"]
        show = which or [k for k, c in (("map", self.chk_t_map), ("density", self.chk_t_dens),
                                        ("stats", self.chk_t_stat)) if c.isChecked()]
        if "map" in show:
            self.show_figure(run, lambda fig: plots.plot_traj_map(
                r, "result", ax=self.map_ax(fig, r.extent, self._site(r)), title=run), run, kind="map",
                figsize=self.map_size(r.extent, self._site(r)))
        if "density" in show:
            self.show_figure(run + " (density)", lambda fig: plots.plot_traj_map(
                r, "density", ax=self.map_ax(fig, r.extent, self._site(r)), title=run + " – density"), run,
                kind="map", figsize=self.map_size(r.extent, self._site(r)))
        if "stats" in show and r.flags is not None:
            self.show_figure(run + " (stats)", lambda fig: plots.plot_traj_stats(r, fig=fig), run,
                             figsize=(9, 5), layout=None)

    @guarded
    def on_explore_traj(self):
        d, c, trajs, name = self.filtered_trajs()
        ok = [i for i, t in enumerate(trajs) if t is not None]
        if not ok:
            raise ValueError("No trajectory found")
        sel = [trajs[i] for i in ok]
        lon = np.concatenate([t.lon for t in sel])
        lat = np.concatenate([t.lat for t in sel])
        extent = (lon.min() - 2, lon.max() + 2, lat.min() - 2, lat.max() + 2)
        by = {"concentration": "conc", "date": "date", "height": "height"}[self.cb_colorby.currentText()]
        def traj_draw(fig, cmap="Spectral_r"):
            ax = self.map_ax(fig, extent, (sel[0].lat[0], sel[0].lon[0]))
            plots.plot_trajectories(sel, color_by=by, values=c[ok], dates=d[ok], extent=extent,
                                    cmap=cmap, ax=ax)
            return ax
        self.show_figure(f"Trajectories ({by})", traj_draw, kind="map",
                         figsize=self.map_size(extent, (sel[0].lat[0], sel[0].lon[0])),
                         cmap_redraw=traj_draw)
        self.log(f"{len(ok)} trajectories shown")

    # ================================================================ Clusters
    def _build_cluster_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        # 1. trajectories
        g = QtWidgets.QFormLayout()
        src = QtWidgets.QLabel("Folder, prefix and extension: those of the Trajectories tab.")
        src.setStyleSheet("color: gray")
        src.setWordWrap(True)
        g.addRow(src)
        self.cb_cl_source = self.reg("clus.source", combo(
            ["dates of the concentration data", "all trajectory files of the folder"],
            "dates of the concentration data"))
        self.cb_cl_source.setToolTip("Concentration dates: Data + Filters tabs. All files: every file of the "
                                     "folder (only the date filters of the Filters tab apply).")
        g.addRow("Trajectories", self.cb_cl_source)
        self.sp_cl_hours = self.reg("clus.hours", ispin(48, 6, 2000))
        self.sp_cl_step = self.reg("clus.step", ispin(1, 1, 48))
        self.sp_cl_skip = self.reg("clus.skip", ispin(1, 1, 1000))
        g.addRow("Hours to cluster", self.sp_cl_hours)
        g.addRow("Endpoint interval (h)", self.sp_cl_step)
        g.addRow("Use one trajectory in", self.sp_cl_skip)
        lay.addWidget(group("1. Trajectories", g))

        # 2. method
        box = QtWidgets.QGroupBox("2. Method")
        mlay = QtWidgets.QVBoxLayout(box)
        g = QtWidgets.QFormLayout()
        self.cb_cl_method = self.reg("clus.method", combo(
            ["HYSPLIT (NOAA programs)", "Python (open source)", "Machine learning (train / predict)"],
            "Python (open source)"))
        g.addRow("Method", self.cb_cl_method)
        mlay.addLayout(g)

        # HYSPLIT
        g = QtWidgets.QFormLayout()
        found = cluster.find_hysplit()
        self.ed_hys_dir = self.reg("clus.hysplit_dir", QtWidgets.QLineEdit(found[0] if found else ""))
        self.ed_hys_dir.setPlaceholderText(r"e.g. C:\hysplit")
        g.addRow("HYSPLIT folder", hrow(self.ed_hys_dir, self._button("…", lambda: self._browse_dir(
            self.ed_hys_dir, "HYSPLIT folder (containing exec)"))))
        self.ed_hys_work = self.reg("clus.work_dir", QtWidgets.QLineEdit())
        self.ed_hys_work.setPlaceholderText("default: <HYSPLIT folder>/cluster/working")
        g.addRow("Working folder", hrow(self.ed_hys_work, self._button("…", lambda: self._browse_dir(
            self.ed_hys_work, "Working folder (no space in the path)"))))
        self.sp_hys_mint = self.reg("clus.min_traj", ispin(0, 0, 100000))
        g.addRow("Min. trajectories per cluster (clusend)", self.sp_hys_mint)
        hnote = QtWidgets.QLabel("Runs cluster, clusend, cluslist, clusmem and trajmean. Each run uses a new "
                                 "sub-folder of the working folder; trajectories are copied there.")
        hnote.setStyleSheet("color: gray")
        hnote.setWordWrap(True)
        g.addRow(hnote)
        self.grp_cl_hys = group("HYSPLIT", g)
        mlay.addWidget(self.grp_cl_hys)

        # Python
        g = QtWidgets.QFormLayout()
        self.cb_cl_algo = self.reg("clus.algorithm", combo(["Ward (HYSPLIT-like)", "k-means"], "Ward (HYSPLIT-like)"))
        g.addRow("Algorithm", self.cb_cl_algo)
        self.sp_cl_hw = self.reg("clus.height_weight", dspin(0, 0, 100, 2, 0.5, " km/100 m"))
        self.sp_cl_hw.setToolTip("Weight of the endpoint height in the distance (0 = horizontal position only, "
                                 "as HYSPLIT)")
        self.sp_cl_hw.setMinimumWidth(130)
        g.addRow("Height weight", self.sp_cl_hw)
        pnote = QtWidgets.QLabel("Distances in km (azimuthal projection centred on the site). Above 6000 "
                                 "trajectories, Ward runs in two stages (k-means micro-clusters, then Ward).")
        pnote.setStyleSheet("color: gray")
        pnote.setWordWrap(True)
        g.addRow(pnote)
        self.grp_cl_py = group("Python", g)
        mlay.addWidget(self.grp_cl_py)

        # Machine learning
        g = QtWidgets.QFormLayout()
        self.cb_ml_train = QtWidgets.QComboBox()
        g.addRow("Known clusters", hrow(self.cb_ml_train, self._button("File…", self.on_ml_label_file)))
        self.cb_ml_model = self.reg("clus.ml_model", QtWidgets.QComboBox())
        for key, label in cluster.MODELS.items():
            self.cb_ml_model.addItem(label, key)
        if not cluster.sklearn_available():
            i = self.cb_ml_model.findData("random_forest")
            self.cb_ml_model.model().item(i).setEnabled(False)
            self.cb_ml_model.setToolTip("Random forest needs scikit-learn (pip install scikit-learn)")
        self.cb_ml_model.setCurrentIndex(self.cb_ml_model.findData(
            "random_forest" if cluster.sklearn_available() else "nearest_mean"))
        g.addRow("Model", self.cb_ml_model)
        g.addRow(hrow(self._button("Train", self.on_ml_train), self._button("Save model…", self.on_ml_save),
                      self._button("Load model…", self.on_ml_load), None))
        self.lbl_ml = QtWidgets.QLabel("No model trained.")
        self.lbl_ml.setWordWrap(True)
        g.addRow(self.lbl_ml)
        mnote = QtWidgets.QLabel("Known clusters: a cluster result of this session, a CSV file (date, cluster) "
                                 "or a HYSPLIT CLUSLIST file. Prediction: trajectories of section 1.")
        mnote.setStyleSheet("color: gray")
        mnote.setWordWrap(True)
        g.addRow(mnote)
        self.grp_cl_ml = group("Machine learning", g)
        mlay.addWidget(self.grp_cl_ml)
        self.ml_model = None
        self.ml_label_file = None


        g = QtWidgets.QFormLayout()
        g.setContentsMargins(0, 0, 0, 0)
        self.sp_cl_pct = self.reg("clus.pct", dspin(30, 1, 500, 0, 5, " %"))
        self.sp_cl_min = self.reg("clus.min", ispin(2, 1, 60))
        self.sp_cl_max = self.reg("clus.max", ispin(10, 2, 60))
        g.addRow("Suggest if the TSV jumps by ≥", self.sp_cl_pct)
        g.addRow("Suggested numbers between", hrow(self.sp_cl_min, "and", self.sp_cl_max, None))
        self.w_cl_sugg = QtWidgets.QWidget()
        self.w_cl_sugg.setLayout(g)
        mlay.addWidget(self.w_cl_sugg)
        self.btn_cl_1 = self._button("▶  1. Run clustering (TSV)", self.on_cluster_step1)
        mlay.addWidget(self.btn_cl_1)
        lay.addWidget(box)

        # 3. number of clusters
        g = QtWidgets.QFormLayout()
        self.sp_cl_n = self.reg("clus.n", ispin(3, 1, 60))
        self.lbl_cl_sugg = QtWidgets.QLabel("run step 1 first")
        self.lbl_cl_sugg.setStyleSheet("color: #c0392b")
        g.addRow("Number of clusters", hrow(self.sp_cl_n, self.lbl_cl_sugg, None))
        self.btn_cl_2 = self._button("▶  2. Make N clusters", self.on_cluster_step2)
        g.addRow(self.btn_cl_2)
        self.grp_cl_n = group("3. Number of clusters", g)
        lay.addWidget(self.grp_cl_n)
        for b in (self.btn_cl_1, self.btn_cl_2):
            b.setMinimumHeight(32)
            b.setStyleSheet("font-weight: bold")

        g = QtWidgets.QGridLayout()
        self.cl_plots = {}
        for i, (key, label, on) in enumerate([
                ("tsv", "TSV curve (with the chosen N)", False), ("means", "Mean trajectories", True),
                ("members", "Trajectories by cluster", False), ("ts", "Concentration time series", True),
                ("conc", "Concentration per cluster", True), ("freq", "Monthly frequency", False),
                ("density", "Trajectory density per cluster", True), ("confusion", "Confusion matrix (ML)", True)]):
            c = self.reg(f"clus.plot_{key}", QtWidgets.QCheckBox(label))
            c.setChecked(on)
            self.cl_plots[key] = c
            g.addWidget(c, i // 2, i % 2)
        f = QtWidgets.QFormLayout()
        self.cb_cl_dmode = self.reg("clus.density_mode", combo(
            ["% of the endpoints (residence time)", "% of the trajectories crossing the cell"],
            "% of the endpoints (residence time)"))
        self.sp_cl_dcell = self.reg("clus.density_cell", dspin(1.0, 0.1, 10, 2, 0.25, "°"))
        self.sp_cl_dhours = self.reg("clus.density_hours", ispin(0, 0, 2000))
        self.sp_cl_dhours.setSpecialValueText("whole trajectories")
        self.sp_cl_dhours.setSuffix(" h")
        self.chk_cl_dlog = self.reg("clus.density_log", QtWidgets.QCheckBox("log colour scale"))
        self.chk_cl_dlog.setChecked(True)
        self.chk_cl_dmean = self.reg("clus.density_mean", QtWidgets.QCheckBox("mean trajectory"))
        self.chk_cl_dmean.setChecked(True)
        f.addRow("Density", self.cb_cl_dmode)
        f.addRow("Cell size", self.sp_cl_dcell)
        f.addRow("Hours before arrival", self.sp_cl_dhours)
        self.cb_cl_dwin = self.reg("clus.density_window", combo(
            ["longitudes / latitudes of the Trajectories tab", "fitted to the trajectories"],
            "longitudes / latitudes of the Trajectories tab"))
        self.cb_cl_dwin.setToolTip("Window of the density maps. The percentages stay relative to the whole "
                                   "cluster, including the points outside the window.")
        f.addRow("Map window", self.cb_cl_dwin)
        f.addRow("", hrow(self.chk_cl_dlog, self.chk_cl_dmean, None))
        self.grp_cl_dens = QtWidgets.QWidget()
        self.grp_cl_dens.setLayout(f)
        f.setContentsMargins(18, 0, 0, 0)
        g.addWidget(self.grp_cl_dens, 4, 0, 1, 2)
        self.cl_plots["density"].toggled.connect(self.grp_cl_dens.setEnabled)
        lay.addWidget(group("Plots", g))
        lay.addStretch(1)
        self.cb_cl_method.currentTextChanged.connect(self._cluster_method_changed)
        self._cluster_method_changed()
        self._hys = None
        self._hys_tsv = None
        self._cl_last = None
        return w

    def _browse_dir(self, edit, title):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, title, edit.text())
        if d:
            edit.setText(d)

    def _cluster_method_changed(self, *_):
        m = self.cb_cl_method.currentText()
        self.grp_cl_hys.setVisible(m.startswith("HYSPLIT"))
        self.grp_cl_py.setVisible(m.startswith("Python"))
        self.grp_cl_ml.setVisible(m.startswith("Machine"))
        ml = m.startswith("Machine")
        self.w_cl_sugg.setVisible(not ml)
        self.grp_cl_n.setVisible(not ml)
        self.btn_cl_1.setText("▶  Predict the clusters" if ml else "▶  1. Run clustering (TSV)")
        if ml:
            self._refresh_ml_sources()

    def _refresh_ml_sources(self):
        cur = self.cb_ml_train.currentText()
        self.cb_ml_train.clear()
        for name, v in self.results.items():
            if v["kind"] == "cluster" and not v["obj"].method.startswith("ML"):
                self.cb_ml_train.addItem(name, ("result", name))
        if self.ml_label_file:
            self.cb_ml_train.addItem(f"File: {os.path.basename(self.ml_label_file)}", ("file", self.ml_label_file))
        if cur and self.cb_ml_train.findText(cur) >= 0:
            self.cb_ml_train.setCurrentText(cur)

    def cluster_input(self):
        """Trajectories of section 1: (dates, paths, trajectories, concentrations or None, pollutant)."""
        from .filters import data_mask
        from .io import traj_filename
        folder, prefix, ext = self.traj_files()
        f = self.filters()
        pollutant, conc = "", None
        if self.cb_cl_source.currentIndex() == 0:
            dates, conc_all, pollutant = self.base_data()
            m = data_mask(dates, conc_all, **f)
            dates, conc = dates[m], conc_all[m]
            paths = [os.path.join(folder, traj_filename(d, prefix, ext)) for d in dates]
        else:
            dates, paths = cluster.trajectory_files(folder, prefix, ext)
            if not len(dates):
                raise ValueError("No file named prefix + yymmddhh in the trajectory folder")
            keys = ("start", "end", "periods", "years", "months", "seasons", "weekdays", "hours")
            m = data_mask(dates, np.ones(len(dates)), **{k: v for k, v in f.items() if k in keys})
            dates, paths = dates[m], [p for p, k in zip(paths, m) if k]
            try:
                d0, c0, pollutant = self.base_data()
                conc = pd.Series(c0, index=d0).groupby(level=0).mean().reindex(dates).to_numpy()
            except Exception:
                conc = None
        skip = self.sp_cl_skip.value()
        if skip > 1:
            sel = np.arange(0, len(dates), skip)
            dates, paths = dates[sel], [paths[i] for i in sel]
            conc = None if conc is None else conc[sel]
        self.log(f"Reading {len(dates)} trajectories…")
        trajs = traj.load_trajectories(dates, folder, prefix, ext, cache=self.traj_cache)
        n_ok = sum(t is not None for t in trajs)
        if not n_ok:
            raise ValueError("No trajectory found: check the folder, the prefix and the dates")
        self.log(f"{n_ok}/{len(dates)} trajectories found")
        # dates without a trajectory file are dropped (as MakeINFILE in ZeFir for Igor)
        ok = np.array([t is not None for t in trajs])
        dates = dates[ok]
        paths = [p for p, k in zip(paths, ok) if k]
        trajs = [t for t in trajs if t is not None]
        conc = None if conc is None else np.asarray(conc)[ok]
        return dates, paths, trajs, conc, pollutant

    def _set_suggestions(self, sugg):
        self.lbl_cl_sugg.setText("suggested: " + ", ".join(str(s) for s in sugg[:5]) if sugg else
                                 "no clear suggestion")
        if sugg:
            self.sp_cl_n.setValue(int(sugg[0]))

    @guarded
    def on_cluster_step1(self):
        m = self.cb_cl_method.currentText()
        if m.startswith("Machine"):
            return self._ml_predict()
        dates, paths, trajs, conc, pol = self.cluster_input()
        if m.startswith("HYSPLIT"):
            hdir = self.ed_hys_dir.text().strip()
            if not hdir or not os.path.isdir(os.path.join(hdir, "exec")):
                raise ValueError("Choose the HYSPLIT folder (the one containing 'exec')")
            self._hys = cluster.HysplitCluster(hdir, self.ed_hys_work.text().strip() or None, log=self.log)
            self._hys.prepare(paths, dates, self.sp_cl_hours.value(), self.sp_cl_step.value(), 1)
            self.log(f"HYSPLIT run folder: {self._hys.run_dir}")
            tsv, sugg = self._hys.run_cluster(self.sp_cl_pct.value(), self.sp_cl_min.value(),
                                              self.sp_cl_max.value(), self.sp_hys_mint.value())
            self._hys_tsv = (tsv, sugg, conc, pol)
            self._set_suggestions(sugg)
            tmp = cluster.ClusterResult("HYSPLIT", self.sp_cl_n.value(), dates, np.zeros(len(dates), int),
                                        tsv=tsv, suggested=sugg)
            self.show_figure("HYSPLIT – TSV", lambda fig: plots.plot_cluster_tsv(tmp, fig.add_subplot()),
                             figsize=(7, 4.5))
            self.log("Choose the number of clusters, then click \"2. Make N clusters\".")
            return
        algo = "ward" if self.cb_cl_algo.currentText().startswith("Ward") else "kmeans"
        res = cluster.cluster_trajectories(
            trajs, dates, n_clusters=None, method=algo, hours=self.sp_cl_hours.value(),
            step=self.sp_cl_step.value(), height_scale=self.sp_cl_hw.value() / 100.0,
            pct=self.sp_cl_pct.value(), conc=conc, pollutant=pol)
        sugg = [s for s in res.suggested if self.sp_cl_min.value() <= s <= self.sp_cl_max.value()]
        res.suggested = sugg
        self._set_suggestions(sugg)
        self.log(f"{res.method}: {res.params['n_trajectories']} trajectories clustered in "
                 f"{res.params['seconds']} s" + (" (two stages)" if res.params.get("two_stage") else ""))
        self._cl_last = res
        self.show_figure(f"{res.method} – TSV", lambda fig: plots.plot_cluster_tsv(res, fig.add_subplot()),
                         figsize=(7, 4.5))
        self.log("Choose the number of clusters, then click \"2. Make N clusters\".")

    @guarded
    def on_cluster_step2(self):
        m = self.cb_cl_method.currentText()
        n = self.sp_cl_n.value()
        if m.startswith("HYSPLIT"):
            if self._hys is None:
                raise ValueError("Run step 1 first")
            tsv, sugg, conc, pol = self._hys_tsv
            res = self._hys.get_clusters(n, conc=conc, pollutant=pol, tsv=tsv, suggested=sugg)
        else:
            if self._cl_last is None:
                raise ValueError("Run step 1 first")
            res = cluster.recut(self._cl_last, n)
            res.suggested = self._cl_last.suggested
        self._cluster_done(res)

    def _cluster_done(self, res):
        name = self.next_run_name(f"Clusters {res.method} N={res.n_clusters}" +
                                  (f" {res.pollutant}" if res.pollutant else ""))
        self.add_result(name, "cluster", res)
        pct = res.percentages
        self.log(f"{name}: " + ", ".join(f"C{k} {pct.get(k, 0):.0f} %" for k in range(1, res.n_clusters + 1))
                 + (f", not clustered {pct.get(0, 0):.0f} %" if 0 in pct.index and pct.get(0, 0) else ""))
        self.show_cluster(name)
        self._refresh_ml_sources()

    def show_cluster(self, name, which=None):
        res = self.results[name]["obj"]
        on = which or [k for k, c in self.cl_plots.items() if c.isChecked()]
        if "tsv" in on and res.tsv is not None:
            self.show_figure(f"{name} (TSV)", lambda fig: plots.plot_cluster_tsv(res, fig.add_subplot()), name,
                             figsize=(7, 4.5))
        if "means" in on or "members" in on:
            def ext(members):
                la = [m["lat"].to_numpy() for m in res.means.values()]
                lo = [m["lon"].to_numpy() for m in res.means.values()]
                if members and res.trajectories:
                    la += [t.lat for t in res.trajectories if t is not None]
                    lo += [t.lon for t in res.trajectories if t is not None]
                la, lo = np.concatenate(la), np.concatenate(lo)
                return (lo.min() - 3, lo.max() + 3, max(la.min() - 3, -90), min(la.max() + 3, 90))
            for key, members in (("means", False), ("members", True)):
                if key in on and res.means:
                    e = ext(members)
                    self.show_figure(f"{name} ({'trajectories' if members else 'means'})",
                                     lambda fig, e=e, m=members: plots.plot_cluster_means(
                                         res, ax=self.map_ax(fig, e, res.site), show_members=m),
                                     name, kind="map", figsize=self.map_size(e, res.site))
        if "ts" in on and res.conc is not None:
            self.show_figure(f"{name} (time series)", lambda fig: plots.plot_cluster_timeseries(res, fig=fig),
                             name, figsize=(10, 4.5), layout=None)
        if "conc" in on and res.conc is not None:
            self.show_figure(f"{name} (concentration)", lambda fig: plots.plot_cluster_conc(res, fig.add_subplot()),
                             name, figsize=(7, 4.5))
        if "density" in on and res.trajectories:
            cell, hours = self.sp_cl_dcell.value(), self.sp_cl_dhours.value() or None
            mode = "endpoints" if self.cb_cl_dmode.currentIndex() == 0 else "trajectories"
            win = None
            if self.cb_cl_dwin.currentIndex() == 0:
                win = (self.sp_lon0.value(), self.sp_lon1.value(), self.sp_lat0.value(), self.sp_lat1.value())
            lon_e, lat_e, dens = cluster.cluster_density(res, cell, mode, hours, win)
            e = (lon_e[0], lon_e[-1], lat_e[0], lat_e[-1])
            n = len(dens)
            a = 1.0 / max(plots.projected_aspect(e, self.projection(), res.site), 0.05)
            ncol = min(range(1, n + 1), key=lambda c: abs(np.log(c * a / np.ceil(n / c) / 1.2)))
            nrow = int(np.ceil(n / ncol))
            width = 10.0
            height = float(np.clip(width / ncol / a * nrow + 1.2 + 0.4 * nrow, 4, 9))
            self.show_figure(f"{name} (density)", lambda fig: plots.plot_cluster_density(
                res, fig, cell=cell, mode=mode, hours=hours, extent=win, log=self.chk_cl_dlog.isChecked(),
                show_mean=self.chk_cl_dmean.isChecked(), projection=self.projection(),
                map_axes=lambda f, ext, sp: self.map_ax(f, ext, res.site, sp)),
                name, kind="map", figsize=(width, height))
        if "freq" in on:
            self.show_figure(f"{name} (frequency)", lambda fig: plots.plot_cluster_frequency(res, fig.add_subplot()),
                             name, figsize=(7, 4.5))

    # ---------- machine learning
    def on_ml_label_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Known clusters", "",
                                                     "CSV, text or CLUSLIST (*.csv *.txt CLUSLIST*);;All files (*)")
        if p:
            self.ml_label_file = p
            self._refresh_ml_sources()
            self.cb_ml_train.setCurrentIndex(self.cb_ml_train.count() - 1)

    @guarded
    def on_ml_train(self):
        src = self.cb_ml_train.currentData()
        if not src:
            raise ValueError("Choose the known clusters: a cluster result of this session or a file")
        if src[0] == "result":
            known = self.results[src[1]]["obj"]
            trajs, labels = known.trajectories, known.labels
        else:
            dates, paths, trajs, conc, pol = self.cluster_input()
            labels = cluster.labels_from_file(src[1], dates)
        model = self.cb_ml_model.currentData()
        clf = cluster.TrajectoryClassifier(model, hours=self.sp_cl_hours.value(), step=self.sp_cl_step.value(),
                                           height_scale=self.sp_cl_hw.value() / 100.0)
        acc = clf.fit(trajs, labels)
        self.ml_model = clf
        self.lbl_ml.setText(f"Model: {cluster.MODELS[model]}, {clf.n_train} trajectories, "
                            f"{len(clf.classes_)} clusters – cross-validation accuracy {100 * acc:.1f} %")
        self.log(f"Model trained ({cluster.MODELS[model]}): cross-validation accuracy {100 * acc:.1f} %")
        if self.cl_plots["confusion"].isChecked():
            self.show_figure("Model – confusion matrix", lambda fig: plots.plot_confusion(
                clf.confusion, fig.add_subplot(), acc), figsize=(6, 5))

    def _ml_predict(self):
        if self.ml_model is None:
            raise ValueError("Train or load a model first")
        dates, paths, trajs, conc, pol = self.cluster_input()
        res = self.ml_model.predict(trajs, dates, conc, pol)
        n_un = int((res.labels == 0).sum())
        if n_un:
            self.log(f"{n_un} trajectories too short for the model ({self.ml_model.hours} h): not classified")
        self._cluster_done(res)

    @guarded
    def on_ml_save(self):
        if self.ml_model is None:
            raise ValueError("No model to save")
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save model", "zefir_model.zefir", "ZeFir model (*.zefir)")
        if p:
            self.ml_model.save(p)
            self.log(f"Model saved: {p}")

    @guarded
    def on_ml_load(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load model", "", "ZeFir model (*.zefir);;All files (*)")
        if p:
            self.ml_model = cluster.TrajectoryClassifier.load(p)
            m = self.ml_model
            self.sp_cl_hours.setValue(m.hours)
            self.sp_cl_step.setValue(m.step)
            self.lbl_ml.setText(f"Model loaded: {cluster.MODELS[m.model]}, {m.n_train} trajectories, "
                                f"{len(m.classes_)} clusters – accuracy {100 * (m.cv_accuracy or 0):.1f} %")
            self.log(f"Model loaded: {p}")

    # ================================================================ Results
    def _build_results_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.result_list = QtWidgets.QListWidget()
        self.result_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.result_list.setMinimumHeight(170)
        self.result_list.itemDoubleClicked.connect(lambda *_: self.on_show_result())
        lay.addWidget(QtWidgets.QLabel("Results (Ctrl+click to select several):"))
        lay.addWidget(self.result_list)
        lay.addWidget(hrow(self._button("Show", self.on_show_result),
                           self._button("Export CSV…", self.on_export_csv),
                           self._button("Delete", self.on_delete_result), None))

        g = QtWidgets.QFormLayout()
        self.cb_cmp_mode = self.reg("results.compare_mode", combo(["absolute", "normalized"], "normalized"))
        g.addRow(hrow(self._button("Compare 2 maps", self.on_compare), self.cb_cmp_mode, None))
        self.chk_ms_norm = self.reg("results.ms_normalize", QtWidgets.QCheckBox("normalize"))
        g.addRow(hrow(self._button("Multisite merging", self.on_multisite), self.chk_ms_norm, None))
        note = QtWidgets.QLabel("Merging uses the weighting and smoothing of the Trajectories tab.")
        note.setStyleSheet("color: gray")
        note.setWordWrap(True)
        g.addRow(note)
        lay.addWidget(group("Trajectory maps", g))

        g = QtWidgets.QFormLayout()
        self.sp_z_lon0 = dspin(-10, -180, 360, 2, 1)
        self.sp_z_lon1 = dspin(0, -180, 360, 2, 1)
        self.sp_z_lat0 = dspin(45, -90, 90, 2, 1)
        self.sp_z_lat1 = dspin(55, -90, 90, 2, 1)
        g.addRow("Longitudes", hrow(self.sp_z_lon0, "→", self.sp_z_lon1))
        g.addRow("Latitudes", hrow(self.sp_z_lat0, "→", self.sp_z_lat1))
        g.addRow(hrow(self._button("Select on the map", self.on_select_zone), None))
        g.addRow(hrow(self._button("Mean", self.on_zone_mean),
                      self._button("Auto detection", self.on_zone_edge),
                      self._button("Travel time", self.on_travel_time), None))
        lay.addWidget(group("Source area (replaces Igor's marquee)", g))
        lay.addStretch(1)
        return w

    def selected_results(self, kind=None, n=None):
        names = [i.data(Qt.UserRole) for i in self.result_list.selectedItems()]
        if not names:
            raise ValueError("Select a result in the Results tab")
        if kind:
            bad = [x for x in names if self.results[x]["kind"] != kind]
            if bad:
                raise ValueError(f"Incompatible result type: {bad[0]}")
        if n is not None and len(names) != n:
            raise ValueError(f"Select exactly {n} results")
        return names

    @guarded
    def on_show_result(self):
        for name in self.selected_results():
            k = self.results[name]["kind"]
            obj = self.results[name]["obj"]
            if k == "wind":
                self.show_wind(name)
            elif k == "traj":
                self.show_traj(name, ["map"])
            elif k == "rose":
                rose_draw = (lambda fig, cmap="Spectral_r", o=obj, t=name: plots.plot_rose(
                    o, ax=fig.add_subplot(projection="polar"), title=t, cmap=cmap))
                self.show_figure(name, rose_draw, name, cmap_redraw=rose_draw)
            elif k == "openair":
                self.show_figure(name, lambda fig, o=obj, t=name: plots.plot_openair(
                    o, ax=fig.add_subplot(projection="polar"), title=t), name)
            elif k == "cluster":
                self.show_cluster(name)
            elif k == "compare":
                self.show_figure(name, lambda fig, o=obj: plots.plot_comparison(
                    o, ax=self.map_ax(fig, self._cmp_extent(o))), name, kind="map",
                    figsize=self.map_size(self._cmp_extent(obj)))

    @staticmethod
    def _cmp_extent(c):
        return (c.lon[0], c.lon[-1] + c.cell_size, c.lat[0], c.lat[-1] + c.cell_size)

    def on_delete_result(self):
        for item in self.result_list.selectedItems():
            self.results.pop(item.data(Qt.UserRole), None)
            self.result_list.takeItem(self.result_list.row(item))

    @guarded
    def on_export_csv(self):
        names = self.selected_results()
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Export folder")
        if not folder:
            return
        for name in names:
            k, obj = self.results[name]["kind"], self.results[name]["obj"]
            safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in name).strip()
            path = os.path.join(folder, safe + ".csv")
            if k == "wind":
                obj.to_dataframe().to_csv(path, index=False)
            elif k == "traj":
                lonc, latc = obj.cell_centers()
                lo, la = np.meshgrid(lonc, latc, indexing="ij")
                pd.DataFrame({"lon": lo.ravel(), "lat": la.ravel(), "result": obj.result.ravel(),
                              "log_n1": obj.traj_density.ravel(), "n": obj.n.ravel(),
                              "weight": obj.weight.ravel()}).to_csv(path, index=False)
                if obj.flags is not None:
                    obj.flags.to_csv(os.path.join(folder, safe + "_trajectories.csv"), index_label="date")
            elif k == "rose":
                pd.DataFrame(obj.freq, index=obj.angle_centers, columns=obj.labels).to_csv(
                    path, index_label="sector")
            elif k == "openair":
                obj.to_csv(path, index=False)
            elif k == "cluster":
                obj.to_dataframe().to_csv(path, index=False)
                obj.means_dataframe().to_csv(os.path.join(folder, safe + "_mean_trajectories.csv"), index=False)
                if obj.tsv is not None:
                    obj.tsv.to_csv(os.path.join(folder, safe + "_tsv.csv"), index=False)
                if obj.conc is not None:
                    obj.conc_stats().to_csv(os.path.join(folder, safe + "_conc_per_cluster.csv"),
                                            index_label="cluster")
            elif k == "compare":
                lonc = obj.lon + obj.cell_size / 2
                latc = obj.lat + obj.cell_size / 2
                lo, la = np.meshgrid(lonc, latc, indexing="ij")
                pd.DataFrame({"lon": lo.ravel(), "lat": la.ravel(), "diff": obj.difference.ravel()}).to_csv(
                    path, index=False)
            params = getattr(obj, "params", None) or self.results[name]["meta"]
            with open(os.path.join(folder, safe + "_parameters.json"), "w", encoding="utf-8") as fh:
                json.dump(_jsonable(params), fh, indent=2, ensure_ascii=False)
            self.log(f"Exported: {path}")

    @guarded
    def on_compare(self):
        a, b = self.selected_results("traj", 2)
        mode = "normalize" if self.cb_cmp_mode.currentText() == "normalized" else "absolute"
        c = traj.compare_maps(self.results[a]["obj"], self.results[b]["obj"], mode)
        name = self.next_run_name(f"Comparison ({a.split(' –')[0]} − {b.split(' –')[0]})")
        self.add_result(name, "compare", c, {"a": a, "b": b, "mode": mode})
        self.log(f"{name}: Spearman = {c.spearman:.3f}, Pearson = {c.pearson:.3f}")
        self.show_figure(name, lambda fig: plots.plot_comparison(c, ax=self.map_ax(fig, self._cmp_extent(c))),
                         name, kind="map", figsize=self.map_size(self._cmp_extent(c)))

    @guarded
    def on_multisite(self):
        names = self.selected_results("traj")
        if len(names) < 2:
            raise ValueError("Select at least 2 trajectory results")
        r = traj.multisite_merge([self.results[n]["obj"] for n in names], normalize=self.chk_ms_norm.isChecked(),
                                 weighting=self.weighting(), smooth=self.sp_smooth.value())
        name = self.next_run_name(f"Multisite ({len(names)} sites)")
        self.add_result(name, "traj", r, {"sources": names})
        self.log(f"{name}: " + ", ".join(names))
        self.show_traj(name, ["map"])

    # ---------- zone
    def current_map_tab(self):
        tab = self.fig_tabs.currentWidget()
        if not isinstance(tab, FigureTab) or tab.map_ax is None:
            raise ValueError("First display a trajectory map (active figure tab)")
        return tab

    @guarded
    def on_select_zone(self):
        tab = self.current_map_tab()

        def onselect(e1, e2):
            # map coordinates (projected) -> lon/lat box
            x0, x1, y0, y1 = plots.axes_to_lonlat(tab.map_ax, *sorted((e1.xdata, e2.xdata)),
                                                  *sorted((e1.ydata, e2.ydata)))
            self.sp_z_lon0.setValue(x0)
            self.sp_z_lon1.setValue(x1)
            self.sp_z_lat0.setValue(y0)
            self.sp_z_lat1.setValue(y1)
            self.log(f"Zone: lon {x0:.2f} → {x1:.2f}, lat {y0:.2f} → {y1:.2f}")

        tab.selector = RectangleSelector(tab.map_ax, onselect, useblit=True, interactive=True,
                                         props=dict(facecolor="none", edgecolor="k", lw=1.5, ls="--"))
        self.log("Draw a rectangle on the active map (click and drag).")

    def zone_box(self):
        return (self.sp_z_lon0.value(), self.sp_z_lon1.value(), self.sp_z_lat0.value(), self.sp_z_lat1.value())

    def zone_result(self):
        try:
            names = self.selected_results("traj")
            return names[0], self.results[names[0]]["obj"]
        except ValueError:
            tab = self.fig_tabs.currentWidget()
            if isinstance(tab, FigureTab) and tab.result_name in self.results \
                    and self.results[tab.result_name]["kind"] == "traj":
                return tab.result_name, self.results[tab.result_name]["obj"]
            raise ValueError("Select a trajectory result (Results tab)")

    @guarded
    def on_zone_mean(self):
        name, r = self.zone_result()
        m = traj.zone_mean(r, *self.zone_box())
        self.log(f"{name} – mean over zone {self.zone_box()}: {m:.4g}")

    @guarded
    def on_zone_edge(self):
        name, r = self.zone_result()
        mean, pct, mask = traj.zone_edge_mean(r, *self.zone_box())
        self.log(f"{name} – detected area: mean = {mean:.4g}, {pct:.1f} % of the map total")

        def draw(fig):
            ax = self.map_ax(fig, r.extent, self._site(r))
            plots.plot_traj_map(r, "result", ax=ax, title=f"{name.split(' –')[0]} – detected area: {pct:.1f} % of total")
            lonc, latc = r.cell_centers()
            kw = {}
            if hasattr(ax, "projection"):
                import cartopy.crs as ccrs
                kw["transform"] = ccrs.PlateCarree()
            ax.contour(lonc, latc, mask.T.astype(float), levels=[0.5], colors="k", linewidths=1.5, **kw)
            x0, x1, y0, y1 = self.zone_box()
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k--", lw=0.8, **kw)
            return ax
        self.show_figure(f"{name} (zone)", draw, name, kind="map", figsize=self.map_size(r.extent, self._site(r)))

    @guarded
    def on_travel_time(self):
        name, r = self.zone_result()
        p = r.params
        if not p.get("folder"):
            raise ValueError("Travel time unavailable for this result (unknown folder)")
        dates = r.flags.index
        trajs = traj.load_trajectories(dates, p["folder"], p["prefix"], p.get("ext", ""), cache=self.traj_cache)
        tt = traj.travel_time(trajs, *self.zone_box())
        n = int(tt.notna().sum())
        if n == 0:
            self.log(f"{name}: no trajectory crosses the zone")
            return
        self.log(f"{name} – travel time: {n} trajectories cross the zone, "
                 f"median {tt.median():.1f} h, mean {tt.mean():.1f} h, min {tt.min():.0f} h, max {tt.max():.0f} h")

        def draw(fig):
            ax = fig.add_subplot()
            ax.hist(tt.dropna(), bins=min(30, max(5, n // 3)), color="C0", edgecolor="white")
            ax.set_xlabel("Time before arrival at the site (h)")
            ax.set_ylabel("Number of trajectories")
            ax.set_title(f"Travel time from the zone – {n} trajectories")
        self.show_figure(f"{name} (travel time)", draw, name, figsize=(7, 4.5))

    # ================================================================ Parameters
    def get_params(self) -> dict:
        out = {}
        for k, w in self.params.items():
            if isinstance(w, QtWidgets.QCheckBox):
                out[k] = w.isChecked()
            elif isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
                out[k] = w.value()
            elif isinstance(w, QtWidgets.QComboBox):
                out[k] = w.currentText()
            elif isinstance(w, QtWidgets.QDateTimeEdit):
                out[k] = qdt_to_ts(w).isoformat()
            elif isinstance(w, QtWidgets.QLineEdit):
                out[k] = w.text()
        out["filter.periods"] = [[a.isoformat(), b.isoformat()] for a, b in self.periods]
        out["map.extra_files"] = [self.map_files.item(i).text() for i in range(self.map_files.count())]
        for key, lw in self.cal_lists.items():
            out[f"filter.calendar.{key}"] = [lw.item(i).data(Qt.UserRole) for i in range(lw.count())
                                             if lw.item(i).checkState() == Qt.Checked]
        return out

    def set_params(self, p: dict):
        for key, lw in self.cal_lists.items():
            vals = p.get(f"filter.calendar.{key}")
            if vals is None:
                continue
            if key == "years":
                self._years_override = set(int(v) for v in vals)
                if lw.count():
                    set_checked(lw, self._years_override)
                    self._years_override = None
            else:
                set_checked(lw, vals)
        old = p.get("filter.season")           # parameter files of version ≤ 0.6
        if old in ("DJF", "MAM", "JJA", "SON"):
            set_checked(self.cal_lists["seasons"], [old])
        if "map.extra_files" in p:
            self.map_files.clear()
            self.map_files.addItems([f for f in p["map.extra_files"] if os.path.exists(f)])
        if "filter.periods" in p:
            self.periods = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in p["filter.periods"]]
            self._periods_changed()
        for k, v in p.items():
            w = self.params.get(k)
            if w is None:
                continue
            if isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
                w.setValue(v)
            elif isinstance(w, QtWidgets.QComboBox):
                if w.findText(str(v)) >= 0:
                    w.setCurrentText(str(v))
            elif isinstance(w, QtWidgets.QDateTimeEdit):
                w.setDateTime(ts_to_qdt(v))
            elif isinstance(w, QtWidgets.QLineEdit):
                w.setText(str(v))

    @guarded
    def on_save_params(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save parameters", "zefir_parameters.json",
                                                     "JSON (*.json)")
        if p:
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(self.get_params(), fh, indent=2, ensure_ascii=False)
            self.log(f"Parameters saved: {p}")

    @guarded
    def on_load_params(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load parameters", "", "JSON (*.json)")
        if p:
            with open(p, encoding="utf-8") as fh:
                self.set_params(json.load(fh))
            self.log(f"Parameters loaded: {p}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return f"<array {o.shape}>"
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if hasattr(o, "__dataclass_fields__"):
        return {"type": type(o).__name__, **_jsonable(o.__dict__)}
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


_windows = []


def launch(block=None):
    """Open the ZeFir interface.

    In Spyder with the "Automatic"/Qt graphics backend, the window opens without
    blocking the console. Otherwise the console waits until the window is closed.
    Returns the window (results are in ``win.results``).
    """
    app = QtWidgets.QApplication.instance()
    created = app is None
    if created:
        app = QtWidgets.QApplication(sys.argv)
    win = ZeFirWindow()
    win.show()
    win.raise_()
    _windows.append(win)
    if block or (block is None and created):
        (app.exec_ if hasattr(app, "exec_") else app.exec)()
    return win


def main():
    """Entry point of the ``zefir-gui`` command: open the interface and wait until it is closed."""
    launch(block=True)


if __name__ == "__main__":
    main()
