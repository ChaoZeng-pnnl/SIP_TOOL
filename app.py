"""SIPNNL desktop interface. Run with Python and numpy/scipy/PySide6."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QPointF, QThread, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QMainWindow, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QTextEdit, QVBoxLayout, QWidget, QSpinBox,
    QCheckBox, QComboBox, QAbstractItemView,
)

from sipy_next.analysis import fit_cole_cole, quality_check, reproducibility, series_features, series_fits, spectral_features
from sipy_next.data import Spectrum, mean_spectrum, read_psip


class AnalysisWorker(QThread):
    result_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, work, parent):
        super().__init__(parent)
        self.work = work

    def run(self):
        try:
            self.result_ready.emit(self.work())
        except Exception as exc:
            self.failed.emit(str(exc))


class SpectrumPlot(QWidget):
    def __init__(self, components_mode=False):
        super().__init__()
        self.components_mode = components_mode
        self.spectrum = None
        self.fit = None
        self.raw_loops = []
        self.highlight = None
        self.setMinimumSize(490, 360)

    def show_spectrum(self, spectrum: Spectrum, fit: dict | None = None,
                      raw_loops: list[Spectrum] | None = None):
        self.spectrum, self.fit = spectrum, fit
        self.raw_loops = raw_loops or []
        self.highlight = None
        self.update()

    def highlight_raw_point(self, loop: int, index: int):
        self.highlight = (loop, index)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f8fafc"))
        if self.spectrum is None:
            painter.setPen(QColor("#64748b"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Open PSIP files to view a spectrum")
            return
        s = self.spectrum
        f = np.log10(s.frequency_hz)
        if len(f) < 2:
            return
        raw_log_frequencies = [np.log10(loop.frequency_hz) for loop in self.raw_loops]
        x_low = min([float(f[0]), *[float(values[0]) for values in raw_log_frequencies]])
        x_high = max([float(f[-1]), *[float(values[-1]) for values in raw_log_frequencies]])
        if x_high <= x_low:
            return
        left, right = 68, self.width() - 28
        plots = [("|Z| (kΩ)", np.abs(s.impedance_ohm) / 1000, "#2563eb"),
                 ("Phase (mrad)", -np.angle(s.impedance_ohm) * 1000, "#059669")]
        components = []
        if self.components_mode:
            plots = [("Z′ (kΩ)", s.impedance_ohm.real / 1000, "#2563eb"),
                     ("−Z″ (kΩ)", -s.impedance_ohm.imag / 1000, "#059669")]
            if self.fit:
                ff = self.fit["fit_frequency_hz"]
                components = [el["r_ohm"] / (1 + (2j * np.pi * ff * el["tau_s"]) ** el["c"])
                              for el in self.fit["elements"]]
        for panel, (label, values, color) in enumerate(plots):
            top = 28 + panel * (self.height() - 30) / 2
            bottom = top + (self.height() - 30) / 2 - 48
            painter.setPen(QColor("#cbd5e1"))
            painter.drawLine(left, int(bottom), right, int(bottom))
            painter.drawLine(left, int(top), left, int(bottom))
            painter.setPen(QColor("#334155"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(12, int(top + 12), label)
            raw_values = [np.abs(loop.impedance_ohm) / 1000 if panel == 0
                          else -loop.phase_rad * 1000 for loop in self.raw_loops]
            if self.components_mode:
                raw_values = [loop.impedance_ohm.real / 1000 if panel == 0
                              else -loop.impedance_ohm.imag / 1000 for loop in self.raw_loops]
            all_values = np.concatenate([values, *raw_values]) if raw_values else values
            if components:
                all_values = np.concatenate([all_values, np.zeros(1),
                    *[z.real / 1000 if panel == 0 else -z.imag / 1000 for z in components]])
            ymin, ymax = float(np.min(all_values)), float(np.max(all_values))
            if ymax == ymin:
                ymax = ymin + 1
            pad = max((ymax - ymin) * .08, 1e-12)
            ymin -= pad
            ymax += pad
            painter.drawText(8, int(bottom - 2), f"{ymin:.3g}")
            painter.drawText(8, int(top + 26), f"{ymax:.3g}")
            def point_at(x, y):
                px = left + (x - x_low) / (x_high - x_low) * (right - left)
                py = bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
                return QPointF(float(px), float(py))
            def path_for(xvalues, yvalues):
                path = QPainterPath()
                for i, (x, y) in enumerate(zip(xvalues, yvalues)):
                    point = point_at(x, y)
                    path.moveTo(point) if i == 0 else path.lineTo(point)
                return path
            painter.setPen(QPen(QColor(color), 2))
            painter.drawPath(path_for(f, values))
            if self.fit is not None:
                fitted = self.fit["fit_impedance_ohm"]
                fit_f = np.log10(self.fit["fit_frequency_hz"])
                fit_y = np.abs(fitted) / 1000 if panel == 0 else -np.angle(fitted) * 1000
                if self.components_mode:
                    fit_y = fitted.real / 1000 if panel == 0 else -fitted.imag / 1000
                painter.setPen(QPen(QColor("#d97706"), 2, Qt.DashLine))
                painter.drawPath(path_for(fit_f, fit_y))
                for number, component in enumerate(components):
                    palette = ["#7c3aed", "#0891b2", "#e11d48", "#65a30d", "#9333ea", "#475569"]
                    painter.setPen(QPen(QColor(palette[number % len(palette)]), 2, Qt.DotLine))
                    component_y = component.real / 1000 if panel == 0 else -component.imag / 1000
                    painter.drawPath(path_for(fit_f, component_y))
                    painter.drawText(int(left + 130 * number), int(top - 9), f"Element {number + 1}")
                if components and panel == 0:
                    painter.setPen(QPen(QColor("#64748b"), 1, Qt.DashDotLine))
                    painter.drawPath(path_for(fit_f, np.full(len(fit_f), self.fit["r_inf_ohm"] / 1000)))
            raw_color = QColor(color)
            raw_color.setAlpha(150)
            painter.setPen(QPen(raw_color, 1))
            painter.setBrush(raw_color)
            for loop, loop_values in zip(self.raw_loops, raw_values):
                for index, (frequency, value) in enumerate(zip(loop.frequency_hz, loop_values)):
                    point = point_at(np.log10(frequency), value)
                    painter.drawEllipse(point, 2.8, 2.8)
                    if self.highlight == (loop.loop, index):
                        painter.setBrush(Qt.NoBrush)
                        painter.setPen(QPen(QColor("#dc2626"), 2))
                        painter.drawEllipse(point, 6.5, 6.5)
                        painter.setPen(QPen(raw_color, 1))
                        painter.setBrush(raw_color)
            painter.setBrush(Qt.NoBrush)
            for tick in np.arange(np.ceil(x_low), np.floor(x_high) + 1):
                px = left + (tick - x_low) / (x_high - x_low) * (right - left)
                painter.setPen(QColor("#64748b"))
                painter.drawText(int(px - 16), int(bottom + 18), f"10^{int(tick)}")
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIPNNL — SIP analysis")
        self.resize(1180, 760)
        self.setStyleSheet("""
            QMainWindow { background: #eef2f6; }
            QLabel { color: #26364a; }
            QPushButton { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 9px; }
            QPushButton:hover { background: #e0edff; border-color: #3b82f6; }
            QPushButton:disabled { color: #94a3b8; }
            QTabWidget::pane { border: 1px solid #d5deea; background: white; }
            QTabBar::tab { padding: 10px 18px; background: #e7edf5; }
            QTabBar::tab:selected { background: white; color: #1d4ed8; }
            QTableWidget, QListWidget, QTextEdit { background: white; border: 1px solid #d5deea; }
            QHeaderView::section { background: #eaf0f7; padding: 6px; border: 0px; }
        """)
        self.worker = None
        self.groups: list[list[Spectrum]] = []
        self.fit = None
        outer = QWidget()
        self.setCentralWidget(outer)
        layout = QVBoxLayout(outer)
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        open_button = QPushButton("Open PSIP files")
        open_button.clicked.connect(self.open_files)
        toolbar.addWidget(open_button)
        toolbar.addWidget(QLabel("Cell constant k (cm):"))
        self.k_edit = QLineEdit()
        self.k_edit.setPlaceholderText("Unknown — impedance only")
        self.k_edit.setMaximumWidth(185)
        self.k_edit.textChanged.connect(self.invalidate_series)
        toolbar.addWidget(self.k_edit)
        toolbar.addWidget(QLabel("Max elements:"))
        self.order = QSpinBox()
        self.order.setRange(1, 6)
        self.order.setValue(3)
        self.order.valueChanged.connect(self.invalidate_series)
        toolbar.addWidget(self.order)
        self.kk_window = QCheckBox("Fit KK-valid window")
        self.kk_window.setChecked(True)
        toolbar.addWidget(self.kk_window)
        toolbar.addStretch()
        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.addWidget(QLabel("Measurements (calendar order)"))
        self.files = QListWidget()
        self.files.currentRowChanged.connect(self.selection_changed)
        side.addWidget(self.files, 1)
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        side.addWidget(self.source_label)
        self.metadata_label = QLabel("")
        side.addWidget(self.metadata_label)
        side.addWidget(QLabel("Spectrum:"))
        self.loop_choice = QComboBox()
        self.loop_choice.currentIndexChanged.connect(self.selection_changed)
        side.addWidget(self.loop_choice)
        qc_button = QPushButton("Check quality")
        qc_button.clicked.connect(self.check_quality)
        side.addWidget(qc_button)
        fit_button = QPushButton("Fit Cole–Cole")
        fit_button.clicked.connect(self.fit_async)
        side.addWidget(fit_button)
        series_button = QPushButton("Analyze series")
        series_button.clicked.connect(self.series_async)
        side.addWidget(series_button)
        export_button = QPushButton("Export series CSV")
        export_button.clicked.connect(self.export_series)
        side.addWidget(export_button)
        splitter.addWidget(sidebar)
        tabs = QTabWidget()
        self.tabs = tabs
        splitter.addWidget(tabs)
        self.plot = SpectrumPlot()
        spectrum_page = QWidget()
        spectrum_layout = QVBoxLayout(spectrum_page)
        spectrum_layout.addWidget(QLabel("Solid line: selected spectrum or loop    •    Dots: raw measurements    •    Orange dashed: Cole–Cole fit"))
        spectrum_splitter = QSplitter(Qt.Vertical)
        spectrum_layout.addWidget(spectrum_splitter, 1)
        spectrum_splitter.addWidget(self.plot)
        self.raw_table = QTableWidget()
        self.raw_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.raw_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.raw_table.setAlternatingRowColors(True)
        self.raw_table.itemSelectionChanged.connect(self.raw_selection_changed)
        spectrum_splitter.addWidget(self.raw_table)
        spectrum_splitter.setSizes([400, 250])
        tabs.addTab(spectrum_page, "Spectrum and raw data")
        component_page = QWidget()
        component_layout = QVBoxLayout(component_page)
        component_layout.addWidget(QLabel("Composite = R∞ + sum of elements · Orange dashed: composite · Colored dotted: elements · Gray: R∞"))
        self.component_plot = SpectrumPlot(components_mode=True)
        component_layout.addWidget(self.component_plot, 1)
        tabs.addTab(component_page, "Model components")
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        tabs.addTab(self.details, "QC and fit")
        self.series_table = QTableWidget()
        tabs.addTab(self.series_table, "Series")
        splitter.setSizes([260, 900])
        self.statusBar().showMessage("Load PSIP exports to begin. Enter k only when calibrated.")

    def cell_constant(self):
        value = self.k_edit.text().strip()
        if not value:
            return None
        k = float(value)
        if not np.isfinite(k) or k <= 0:
            raise ValueError("Cell constant k must be positive and in cm")
        return k

    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Open O&E PSIP exports", "", "CSV files (*.csv)")
        if paths:
            self.load_paths(paths)

    def invalidate_series(self, *_):
        if hasattr(self, "_series_features"):
            del self._series_features
        if hasattr(self, "_series_fits"):
            del self._series_fits

    def load_paths(self, paths):
        try:
            known = {group[0].source.resolve(): group for group in self.groups}
            for path in paths:
                known[Path(path).resolve()] = read_psip(path)
            self.groups = sorted(known.values(), key=lambda group: group[0].acquired_at)
        except Exception as exc:
            QMessageBox.warning(self, "Import failed", str(exc))
            return
        self.files.clear()
        self.invalidate_series()
        for group in self.groups:
            self.files.addItem(f"{group[0].acquired_at:%Y-%m-%d %H:%M}")
            self.files.item(self.files.count() - 1).setToolTip(group[0].source.name)
        if self.groups:
            self.files.setCurrentRow(0)
        self.statusBar().showMessage(f"Imported {len(self.groups)} dated measurements")

    def selected_spectrum(self):
        index = self.files.currentRow()
        if index < 0 or index >= len(self.groups):
            raise ValueError("Select a measurement first")
        loops = self.groups[index]
        choice = self.loop_choice.currentData()
        if choice is None or choice == 0:
            return mean_spectrum(loops)
        return next(loop for loop in loops if loop.loop == choice)

    def visible_raw_loops(self) -> list[Spectrum]:
        index = self.files.currentRow()
        if index < 0 or index >= len(self.groups):
            return []
        choice = self.loop_choice.currentData()
        loops = self.groups[index]
        return loops if not choice else [loop for loop in loops if loop.loop == choice]

    def populate_raw_table(self, loops: list[Spectrum]):
        headers = ["Loop", "Channel", "Frequency (Hz)", "Magnitude (ratio)",
                   "Phase shift (rad)", "Recorded impedance (Ω)",
                   "Recomputed |Z| (Ω)", "Time stamp (s)"]
        records = [(loop, i) for loop in loops for i in range(len(loop.frequency_hz) - 1, -1, -1)]
        self.raw_table.blockSignals(True)
        self.raw_table.clear()
        self.raw_table.setColumnCount(len(headers))
        self.raw_table.setHorizontalHeaderLabels(headers)
        self.raw_table.setRowCount(len(records))
        for row, (loop, index) in enumerate(records):
            recorded = loop.impedance_recorded_ohm[index]
            values = [str(loop.loop), loop.channel, f"{loop.frequency_hz[index]:.9g}",
                      f"{loop.magnitude_ratio[index]:.9g}", f"{loop.phase_rad[index]:.9g}",
                      f"{recorded:.9g}" if np.isfinite(recorded) else "",
                      f"{abs(loop.impedance_ohm[index]):.9g}", f"{loop.elapsed_s[index]:.9g}"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.UserRole, (loop.loop, index))
                self.raw_table.setItem(row, column, item)
        self.raw_table.resizeColumnsToContents()
        self.raw_table.blockSignals(False)

    def raw_selection_changed(self):
        row = self.raw_table.currentRow()
        if row >= 0 and self.raw_table.item(row, 0) is not None:
            loop, index = self.raw_table.item(row, 0).data(Qt.UserRole)
            self.plot.highlight_raw_point(loop, index)

    def selection_changed(self, *_):
        index = self.files.currentRow()
        if index < 0 or index >= len(self.groups):
            return
        self.source_label.setText(self.groups[index][0].source.name)
        self.metadata_label.setText(
            f"{self.groups[index][0].channel} · Current resistor: "
            f"{self.groups[index][0].current_resistor_ohm:g} Ω"
        )
        current = self.loop_choice.currentData()
        self.loop_choice.blockSignals(True)
        self.loop_choice.clear()
        self.loop_choice.addItem("Mean of loops", 0)
        for loop in self.groups[index]:
            self.loop_choice.addItem(f"Loop {loop.loop}", loop.loop)
        pos = self.loop_choice.findData(current)
        self.loop_choice.setCurrentIndex(max(0, pos))
        self.loop_choice.blockSignals(False)
        self.fit = None
        raw_loops = self.visible_raw_loops()
        self.plot.show_spectrum(self.selected_spectrum(), raw_loops=raw_loops)
        self.component_plot.show_spectrum(self.selected_spectrum(), raw_loops=raw_loops)
        self.populate_raw_table(raw_loops)
        self.details.clear()

    def check_quality(self):
        try:
            spectrum = self.selected_spectrum()
            qc = quality_check(spectrum)
            features = spectral_features(spectrum, self.cell_constant())
        except Exception as exc:
            QMessageBox.warning(self, "Quality check failed", str(exc))
            return
        self.details.setPlainText(
            f"{spectrum.source.name} · {'mean' if spectrum.loop == 0 else 'loop ' + str(spectrum.loop)}\n"
            f"Acquired: {spectrum.acquired_at:%Y-%m-%d %H:%M:%S}\n"
            f"Frequencies: {len(spectrum.frequency_hz)}\n\n"
            f"KK status: {'PASS' if qc.passed else 'REVIEW'}\n"
            f"Valid band: {qc.valid_range_hz[0]:.4g}–{qc.valid_range_hz[1]:.4g} Hz\n"
            f"Decade coverage: {qc.coverage:.1%}\n"
            f"Complex RMS residual: {qc.rms_residual_pct:.3g}%\n"
            f"Outlier frequencies: {qc.outliers or 'none'}\n\n"
            f"Phase peak: {features['phase_peak_mrad']:.3g} mrad at {features['phase_peak_hz']:.4g} Hz\n"
            f"Phase at 1 Hz: {features['phase_at_1hz_mrad']!s} mrad\n"
            f"Conductivity: {features['conductivity'] or 'cell constant required'}"
        )
        self.statusBar().showMessage("KK quality check complete")

    def fit_selected(self):
        try:
            spectrum = self.selected_spectrum()
            result = fit_cole_cole(spectrum, self.order.value(), self.kk_window.isChecked())
        except Exception as exc:
            QMessageBox.warning(self, "Fit failed", str(exc))
            return
        self.display_fit(spectrum, result)

    def display_fit(self, spectrum, result):
        self.fit = result
        self.plot.show_spectrum(spectrum, result, self.visible_raw_loops())
        self.component_plot.show_spectrum(spectrum, result, self.visible_raw_loops())
        self.tabs.setCurrentIndex(1)
        lines = [f"{spectrum.source.name} — Cole–Cole impedance fit",
                 f"Selected: {result['n_elements']} element(s), BIC {result['bic']:.2f}",
                 f"R∞: {result['r_inf_ohm']:.4g} Ω",
                 f"Physical: {result['physical']['is_physical']}",
                 f"Parameter near bound: {result['at_bound']['any_at_bound']}", ""]
        for i, element in enumerate(result["elements"], 1):
            lines.append(f"Element {i}: R={element['r_ohm']:.4g} Ω, τ={element['tau_s']:.4g} s, c={element['c']:.4g}")
            lines.append(f"  Standard errors: R={element['r_std_ohm']}, τ={element['tau_std_s']}, c={element['c_std']}")
            lines.append(f"  τ resolved in measured band: {element['tau_resolved']}")
        lines.extend(["", "Candidate models:"])
        lines.extend(f"  {c['n_elements']} element(s): BIC={c['bic']}, physical={c['physical']}" for c in result["candidates"])
        self.details.setPlainText("\n".join(lines))
        self.statusBar().showMessage("Cole–Cole fit complete; dashed orange curve is the model")

    def start_work(self, work, callback):
        if self.worker is not None and self.worker.isRunning():
            return
        self.statusBar().showMessage("Analyzing… You can continue viewing plots and results.")
        self._locked_controls = self.findChildren(QPushButton) + [self.files, self.loop_choice, self.order, self.k_edit, self.kk_window]
        for control in self._locked_controls:
            control.setEnabled(False)
        self.worker = AnalysisWorker(work, self)
        self.worker.result_ready.connect(callback)
        self.worker.failed.connect(lambda message: QMessageBox.warning(self, "Analysis failed", message))
        self.worker.finished.connect(self.work_finished)
        self.worker.start()

    def work_finished(self):
        for control in self._locked_controls:
            control.setEnabled(True)
        self.statusBar().showMessage("Analysis finished")

    def fit_async(self):
        try:
            spectrum = self.selected_spectrum()
            order, use_kk = self.order.value(), self.kk_window.isChecked()
            self.start_work(lambda: fit_cole_cole(spectrum, order, use_kk),
                            lambda result: self.display_fit(spectrum, result))
        except Exception as exc:
            QMessageBox.warning(self, "Fit failed", str(exc))

    def series_async(self):
        if not self.groups:
            return
        try:
            groups, k, order = list(self.groups), self.cell_constant(), self.order.value()
            def calculate():
                features = series_features(groups, k)
                fits = series_fits(groups, order)
                return features, fits, reproducibility(fits)
            self.start_work(calculate, lambda result: self.display_series(*result))
        except Exception as exc:
            QMessageBox.warning(self, "Series analysis failed", str(exc))

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.statusBar().showMessage("Wait for the current analysis to finish before closing.")
            event.ignore()
        else:
            event.accept()

    def analyze_series(self):
        if not self.groups:
            QMessageBox.information(self, "No data", "Open PSIP files first")
            return
        try:
            features = series_features(self.groups, self.cell_constant())
            fits = series_fits(self.groups, self.order.value())
            scatter = reproducibility(fits)
        except Exception as exc:
            QMessageBox.warning(self, "Series analysis failed", str(exc))
            return
        self.display_series(features, fits, scatter)

    def display_series(self, features, fits, scatter):
        self._series_features = features
        self._series_fits = fits
        headings = ["Acquired", "File", "Phase 1 Hz (mrad)", "Phase peak (mrad)",
                    "σ′ low (µS/cm)", "KK", "Fit terms", "τ₁ (s)", "Fit status"]
        self.series_table.setColumnCount(len(headings))
        self.series_table.setHorizontalHeaderLabels(headings)
        self.series_table.setRowCount(len(features))
        for row, (feature, fit) in enumerate(zip(features, fits)):
            values = [feature["acquired_at"].strftime("%Y-%m-%d %H:%M"), feature["source"],
                      feature["phase_at_1hz_mrad"], feature["phase_peak_mrad"],
                      (feature["conductivity"] or {}).get("real_low_us_cm"),
                      "PASS" if fit.get("kk_passed") else ("REVIEW" if fit.get("ok") else ""),
                      fit.get("n_elements"), fit.get("elements", [{}])[0].get("tau_s") if fit.get("ok") else None,
                      "OK" if fit.get("ok") else fit.get("error")]
            for col, value in enumerate(values):
                self.series_table.setItem(row, col, QTableWidgetItem("" if value is None else str(value)))
        self.series_table.resizeColumnsToContents()
        self.tabs.setCurrentIndex(3)
        self.details.setPlainText("Series reproducibility\n" + "\n".join(f"{key}: {value}" for key, value in scatter.items()))
        self.statusBar().showMessage("Series analysis complete; timestamps use acquisition dates")

    def export_series(self):
        if not hasattr(self, "_series_features"):
            self.series_async()
            self.statusBar().showMessage("Preparing series results… Click Export series CSV when analysis finishes.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export series analysis", "sipy_next_series.csv", "CSV files (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["acquired_at", "source", "n_loops", "phase_at_1hz_mrad", "phase_peak_mrad", "phase_peak_hz", "sigma_real_low_us_cm", "sigma_imag_peak_us_cm", "kk_passed", "kk_outliers", "fit_ok", "fit_elements", "bic", "tau1_s", "tau1_std_s", "tau1_resolved", "c1", "fit_error"])
            for feature, fit in zip(self._series_features, self._series_fits):
                sigma = feature["conductivity"] or {}
                element = fit.get("elements", [{}])[0] if fit.get("ok") else {}
                writer.writerow([feature["acquired_at"].isoformat(), feature["source"], feature["n_loops"],
                                 feature["phase_at_1hz_mrad"], feature["phase_peak_mrad"], feature["phase_peak_hz"],
                                 sigma.get("real_low_us_cm"), sigma.get("imag_peak_us_cm"),
                                 fit.get("kk_passed"), fit.get("kk_outliers"), fit.get("ok"),
                                 fit.get("n_elements"), fit.get("bic"), element.get("tau_s"),
                                 element.get("tau_std_s"), element.get("tau_resolved"), element.get("c"), fit.get("error")])
        self.statusBar().showMessage(f"Exported {path}")


def main():
    app = QApplication(sys.argv)
    # The local extracted Qt runtime has no populated system font database.
    if not QFontDatabase.families():
        font_path = Path(r"C:\Windows\Fonts\segoeui.ttf")
        if font_path.exists():
            QFontDatabase.addApplicationFont(str(font_path))
    app.setFont(QFont("Segoe UI", 10))
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.load_paths(sys.argv[1:])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
