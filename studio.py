"""SIPNNL desktop workflow organized like SIPy Studio."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
    QLabel,QPushButton,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QCheckBox,QListWidget,
    QTabWidget,QSplitter,QTableWidget,QTableWidgetItem,QFileDialog,QMessageBox,QTextEdit,
    QProgressBar,QAbstractItemView)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from app import AnalysisWorker
from sipy_next.data import mean_spectrum
from sipy_next.analysis import quality_check, series_features, series_fits, reproducibility
from sipy_next import workflows as wf


def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,complex):return {"real":value.real,"imag":value.imag}
    if hasattr(value,"isoformat"):return value.isoformat()
    raise TypeError(type(value).__name__)


class Chart(QWidget):
    def __init__(self):
        super().__init__();layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.figure=Figure(figsize=(8,5),layout="constrained")
        self.canvas=FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas,self));layout.addWidget(self.canvas,1)
        self.raw_loops=[]

    def axes(self,n=1):
        self.figure.clear()
        return np.atleast_1d(self.figure.subplots(n,1))

    def finish(self):
        for ax in self.figure.axes:
            ax.grid(True,alpha=.2)
            handles,_=ax.get_legend_handles_labels()
            if handles:ax.legend(fontsize=8,loc="best")
        self.canvas.draw_idle()


class StudioWindow(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle("SIPNNL — Spectral induced polarization")
        self.resize(1420,940);self.worker=None;self.records={};self.factors={};self.fit=None
        self.setStyleSheet("""QMainWindow{background:#edf2f7} QPushButton{padding:7px 12px;background:white;border:1px solid #bccbdc;border-radius:4px}
        QPushButton:hover{background:#dbeafe} QTabBar::tab{padding:10px 13px;background:#e5edf5} QTabBar::tab:selected{background:white;color:#1257a4}
        QTableWidget,QListWidget,QTextEdit{background:white;border:1px solid #cfdae7} QHeaderView::section{background:#eaf0f7;padding:5px}
        QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox{padding:4px} QLabel{color:#263b53}""")
        root=QWidget();self.setCentralWidget(root);outer=QVBoxLayout(root)
        bar=QHBoxLayout();outer.addLayout(bar)
        self.open_button=self.button("Open file(s)",self.open_files,bar)
        self.format=QComboBox();self.format.addItems(["O&E PSIP","Custom CSV"]);bar.addWidget(self.format)
        self.delimiter=QComboBox();self.delimiter.addItems(["Comma","Tab","Semicolon"]);bar.addWidget(self.delimiter)
        bar.addWidget(QLabel("Skip rows"));self.skip=QSpinBox();self.skip.setRange(0,10000);bar.addWidget(self.skip)
        bar.addWidget(QLabel("Channel"));self.channel=QComboBox();bar.addWidget(self.channel)
        bar.addWidget(QLabel("Loop"));self.loop_choice=QComboBox();bar.addWidget(self.loop_choice)
        self.phase_correct=QCheckBox("Phase correction");bar.addWidget(self.phase_correct);bar.addStretch()
        filters=QHBoxLayout();outer.addLayout(filters)
        filters.addWidget(QLabel("Frequency range (Hz)"));self.low=QLineEdit();self.high=QLineEdit()
        for control,text in [(self.low,"minimum"),(self.high,"maximum")]:control.setPlaceholderText(text);control.setMaximumWidth(120);filters.addWidget(control)
        self.noise=QCheckBox("Exclude noisy loops");filters.addWidget(self.noise)
        self.noise_limit=QDoubleSpinBox();self.noise_limit.setRange(.01,1000);self.noise_limit.setValue(10);self.noise_limit.setSuffix(" %");filters.addWidget(self.noise_limit)
        self.button("Apply / refresh",self.refresh,filters);self.metadata=QLabel("Open measurements to begin");filters.addWidget(self.metadata,1)
        split=QSplitter();outer.addWidget(split,1);self.files=QListWidget();self.files.setMaximumWidth(245);split.addWidget(self.files)
        self.tabs=QTabWidget();split.addWidget(self.tabs);split.setSizes([220,1200])
        self.progress=QProgressBar();self.progress.setRange(0,0);self.progress.hide();outer.addWidget(self.progress)
        self.import_page,self.import_layout=self.page("Import Data")
        import_options=self.row(self.import_layout)
        import_options.addWidget(QLabel("Current resistor override (Ω, optional; applied on import)"))
        self.resistor_override=QLineEdit();self.resistor_override.setPlaceholderText("Use PSIP metadata");import_options.addWidget(self.resistor_override)
        self.raw_table=QTableWidget();self.raw_table.setEditTriggers(QAbstractItemView.NoEditTriggers);self.raw_table.setAlternatingRowColors(True)
        self.import_layout.addWidget(QLabel("Original measurements: select a channel and loop above. Missing recorded impedance is left blank."))
        self.import_layout.addWidget(self.raw_table,1);self.button("Export displayed data",self.export_raw,self.import_layout)
        self.make_geometry();self.make_spectra();self.make_single();self.make_models();self.make_debye();self.make_hw();self.make_kk();self.make_series();self.make_help()
        self.files.currentRowChanged.connect(self.file_changed)
        self.channel.currentIndexChanged.connect(self.channel_changed)
        self.loop_choice.currentIndexChanged.connect(self.refresh)
        self.statusBar().showMessage("Ready")

    def page(self,name):
        page=QWidget();layout=QVBoxLayout(page);self.tabs.addTab(page,name);return page,layout

    def button(self,text,callback,layout):
        button=QPushButton(text);button.clicked.connect(callback);layout.addWidget(button);return button

    def row(self,layout):
        row=QHBoxLayout();layout.addLayout(row);return row

    def combo(self,items,layout):
        combo=QComboBox();combo.addItems(items);layout.addWidget(combo);return combo

    def make_geometry(self):
        self.geometry_page,layout=self.page("Geometric Factor")
        layout.addWidget(QLabel("Convention: resistivity [Ω cm] = k [cm] × impedance [Ω]. Conductivity [S/m] = 100 / (k × Z)."))
        row=self.row(layout);row.addWidget(QLabel("Cell constant k (cm), selected channel"));self.k_edit=QLineEdit();self.k_edit.setPlaceholderText("Unknown");row.addWidget(self.k_edit)
        self.button("Apply k",self.apply_geometry,row);self.button("Save factors",self.save_factors,row);self.button("Load factors",self.load_factors,row)
        layout.addWidget(QLabel("Calibration: enter known fluid conductivity (S/m) and measured impedance magnitude (Ω), normally near 1 Hz. A through-origin conductance fit estimates k."))
        self.calibration=QTableWidget(6,2);self.calibration.setHorizontalHeaderLabels(["Fluid conductivity (S/m)","Measured |Z| (Ω)"]);layout.addWidget(self.calibration)
        self.button("Use loaded runs at 1 Hz",self.seed_calibration,layout);self.button("Fit calibration and apply k",self.fit_calibration,layout)
        self.geometry_chart=Chart();layout.addWidget(self.geometry_chart,1)

    def make_spectra(self):
        self.spectra_page,layout=self.page("Spectra");row=self.row(layout)
        self.quantity=self.combo(["Impedance + phase","Complex conductivity","Complex resistivity","Nyquist"],row)
        self.quantity.currentIndexChanged.connect(self.refresh)
        self.button("Export processed spectrum",self.export_spectrum,row)
        self.plot=Chart();layout.addWidget(self.plot,1)

    def make_single(self):
        self.single_page,layout=self.page("Single Frequency");row=self.row(layout)
        row.addWidget(QLabel("Frequency (Hz)"));self.single_f=QDoubleSpinBox();self.single_f.setDecimals(6);self.single_f.setRange(.000001,1e9);self.single_f.setValue(1);row.addWidget(self.single_f)
        self.time_axis=self.combo(["Calendar","Stacked","Measurement elapsed"],row)
        self.single_quantity=self.combo(["Impedance","Phase","Real conductivity","Imaginary conductivity"],row)
        self.button("Extract",self.extract_single,row)
        row=self.row(layout);self.trend_kind=self.combo(["Linear","Polynomial","Power law","Logarithmic","Exponential","Savitzky–Golay"],row)
        row.addWidget(QLabel("Degree"));self.degree=QSpinBox();self.degree.setRange(1,6);self.degree.setValue(2);row.addWidget(self.degree)
        self.weights=QLineEdit();self.weights.setPlaceholderText("Optional weights, comma separated");row.addWidget(self.weights)
        self.button("Fit trend",self.fit_trend,row);self.button("Export points / trend",self.export_single,row)
        self.single_chart=Chart();layout.addWidget(self.single_chart,1);self.single_table=QTableWidget();layout.addWidget(self.single_table)

    def make_models(self):
        self.model_page,layout=self.page("Cole–Cole Fit");row=self.row(layout)
        self.family=self.combo(["Remote RQ","Remote Pelton","Remote HN","Standard","Generalized","Pelton conductivity","Cole–Davidson","Imaginary conductivity only"],row)
        self.automatic=QCheckBox("Automatic order (BIC)");self.automatic.setChecked(True);row.addWidget(self.automatic)
        self.order=QSpinBox();self.order.setRange(1,6);self.order.setValue(3);row.addWidget(QLabel("Elements / maximum"));row.addWidget(self.order)
        self.kk_window=QCheckBox("Use KK band, exclude outliers");self.kk_window.setChecked(True);row.addWidget(self.kk_window)
        self.dielectric=QCheckBox("High-frequency dielectric term");row.addWidget(self.dielectric)
        self.button("Fit",self.fit_async,row);self.button("Export model + parameters",self.export_model,row)
        layout.addWidget(QLabel("Remote models fit impedance; original SIPy model families fit calibrated conductivity. Components add in the displayed complex domain."))
        self.model_tabs=QTabWidget();layout.addWidget(self.model_tabs,1)
        self.model_chart=Chart();self.model_tabs.addTab(self.model_chart,"Curves and residuals")
        result_page=QWidget();results=QVBoxLayout(result_page)
        self.details=QTextEdit();self.details.setReadOnly(True);results.addWidget(self.details,1)
        self.parameter_table=QTableWidget();self.parameter_table.setEditTriggers(QAbstractItemView.NoEditTriggers);results.addWidget(self.parameter_table,1)
        self.model_tabs.addTab(result_page,"Parameters and diagnostics")
        self.family.currentIndexChanged.connect(self.model_controls);self.model_controls()

    def model_controls(self):
        remote=self.family.currentText().startswith("Remote")
        for control in (self.automatic,self.order,self.kk_window):control.setEnabled(remote)
        self.dielectric.setEnabled(not remote)

    def make_debye(self):
        self.debye_page,layout=self.page("Debye Decomposition");row=self.row(layout)
        row.addWidget(QLabel("Relaxation bins"));self.bins=QSpinBox();self.bins.setRange(10,200);self.bins.setValue(60);row.addWidget(self.bins)
        row.addWidget(QLabel("Regularization λ"));self.regularization=QDoubleSpinBox();self.regularization.setDecimals(5);self.regularization.setRange(0,1000);self.regularization.setValue(.1);row.addWidget(self.regularization)
        row.addWidget(QLabel("Imaginary weight"));self.imag_weight=QDoubleSpinBox();self.imag_weight.setRange(.01,100);self.imag_weight.setValue(1);row.addWidget(self.imag_weight)
        self.button("Decompose",self.run_debye,row);self.button("Export fit + distribution",self.export_debye,row)
        self.debye_chart=Chart();layout.addWidget(self.debye_chart,1);self.debye_info=QLabel("");layout.addWidget(self.debye_info)

    def make_hw(self):
        self.hw_page,layout=self.page("Halverson–Wait");row=self.row(layout)
        self.button("Fit Halverson–Wait",self.run_hw,row);self.button("Export fit + parameters",lambda:self.export_model(self.hw_result,"halverson_wait") if hasattr(self,"hw_result") else None,row)
        self.hw_chart=Chart();layout.addWidget(self.hw_chart,1);self.hw_details=QTextEdit();self.hw_details.setReadOnly(True);self.hw_details.setMaximumHeight(180);layout.addWidget(self.hw_details)

    def make_kk(self):
        self.kk_page,layout=self.page("KK Quality");row=self.row(layout)
        self.button("Check quality",self.check_quality,row);self.button("Export KK reconstruction + flags",self.export_kk,row)
        self.kk_info=QLabel("Green: suggested usable band. Red crosses: flagged frequencies. Gray: outside band. Screening result, not proof of causality.");self.kk_info.setWordWrap(True);layout.addWidget(self.kk_info)
        self.kk_chart=Chart();layout.addWidget(self.kk_chart,1)

    def make_series(self):
        self.series_page,layout=self.page("Series Analysis");row=self.row(layout)
        self.button("Analyze channel across runs",self.series_async,row);self.button("Export series CSV",self.export_series,row)
        layout.addWidget(QLabel("Batch KK, spectral features, RQ model selection, and reproducibility. Uses current channel, frequency filters, and correction settings."))
        self.series_table=QTableWidget();layout.addWidget(self.series_table,1);self.series_details=QTextEdit();self.series_details.setReadOnly(True);self.series_details.setMaximumHeight(180);layout.addWidget(self.series_details)

    def make_help(self):
        _,layout=self.page("Help");help=QTextEdit();help.setReadOnly(True);layout.addWidget(help)
        help.setPlainText("SIPNNL\n\nWorkflow: Import Data → Geometric Factor → Spectra → Single Frequency / model tabs.\n\n"
            "Import: PSIP single/multiple channels; custom delimited CSV with Frequency[Hz], Phase_Shift[rad], Impedance[Ohms] or Magnitude[ratio], optional Loop, TimeStamp[Sec], Chan. Custom files need acquired_at / DateTime or a YYYYMMDD filename.\n\n"
            "Plot toolbar: pan, zoom, reset, save image. CSV export buttons save data and separate parameter JSON where relevant.\n\n"
            "KK: fits an RC basis to complex impedance; residuals normalized by |Z|. Suggested band and robust outlier flags are heuristic. A point may be flagged inside the suggested band. Fits using KK remove both outside-band and flagged points.\n\n"
            "Original model families and workflows are reimplemented; this is not an exact replica of SIPy Studio's solvers or file formats. Debye regularization and model initialization are explicit alternatives. Calibrated sample data and synthetic recovery tests are needed before treating parameters as physical estimates.\n\n"
            "Noise filtering reproduces the adjacent-relative-change heuristic; it may reject smooth dispersive spectra. The status line reports exclusions.\n\n"
            "Calendar time preserves date gaps. Stacked time intentionally removes gaps. Standard errors describe local solver uncertainty, not between-run repeatability. Imaginary-only fits cannot independently determine DC conductivity.")

    def guard(self,action):
        try:return action()
        except Exception as exc:self.statusBar().showMessage(str(exc));QMessageBox.warning(self,"SIPNNL",str(exc))

    def open_files(self):
        paths,_=QFileDialog.getOpenFileNames(self,"Import measurements","","Data (*.csv *.txt *.tsv)")
        if paths:self.load_paths(paths)

    def load_paths(self,paths):
        def load():
            updated=dict(self.records)
            for path in paths:
                resolved=str(Path(path).resolve());updated[resolved]=wf.load_measurements(resolved,[",","\t",";"][self.delimiter.currentIndex()],self.skip.value(),self.format.currentIndex()==1,
                    float(self.resistor_override.text()) if self.resistor_override.text().strip() else None)
            self.records=updated;self.files.blockSignals(True);self.files.clear()
            self.paths=sorted(updated,key=lambda p:updated[p][0].acquired_at)
            for path in self.paths:self.files.addItem(f"{updated[path][0].acquired_at:%Y-%m-%d %H:%M}\n{Path(path).name}")
            self.files.blockSignals(False);self.files.setCurrentRow(0)
            self.statusBar().showMessage(f"Imported {len(self.paths)} files")
        self.guard(load)

    def file_changed(self,*_):
        if self.files.currentRow()<0:return
        self.channel.blockSignals(True);previous=self.channel.currentText();self.channel.clear()
        self.channel.addItems(sorted({s.channel for s in self.records[self.paths[self.files.currentRow()]]}))
        if previous in [self.channel.itemText(i) for i in range(self.channel.count())]:self.channel.setCurrentText(previous)
        self.channel.blockSignals(False);self.channel_changed()

    def channel_changed(self,*_):
        if not self.records:return
        self.k_edit.setText(str(self.factors.get(self.channel.currentText(),"")))
        self.loop_choice.blockSignals(True);self.loop_choice.clear();self.loop_choice.addItem("Mean of loops",0)
        for s in self.raw_loops():self.loop_choice.addItem(str(s.loop),s.loop)
        self.loop_choice.blockSignals(False);self.refresh()

    def raw_loops(self):
        if self.files.currentRow()<0:return []
        return [s for s in self.records[self.paths[self.files.currentRow()]] if s.channel==self.channel.currentText()]

    def prepared_loops(self,loops):
        selected=[s for s in loops if not self.noise.isChecked() or wf.noise_score(s)<=self.noise_limit.value()]
        if not selected:raise ValueError("All loops excluded by the noise threshold")
        return [wf.prepare(s,float(self.low.text()) if self.low.text() else None,float(self.high.text()) if self.high.text() else None,self.phase_correct.isChecked()) for s in selected]

    def visible_raw_loops(self):
        loops=self.prepared_loops(self.raw_loops());choice=self.loop_choice.currentData()
        return loops if not choice else [s for s in loops if s.loop==choice]

    def selected_spectrum(self):
        loops=self.visible_raw_loops()
        if not loops:raise ValueError("Selected loop was excluded")
        return mean_spectrum(loops) if not self.loop_choice.currentData() else loops[0]

    def channel_groups(self):
        groups=[]
        for path in self.paths:
            loops=[s for s in self.records[path] if s.channel==self.channel.currentText()]
            if loops:groups.append(self.prepared_loops(loops))
        return groups

    def cell_constant(self):return self.factors.get(self.channel.currentText())

    def fill_table(self,table,rows):
        table.clear()
        if not rows:table.setRowCount(0);return
        keys=list(rows[0]);table.setColumnCount(len(keys));table.setHorizontalHeaderLabels(keys);table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,key in enumerate(keys):
                value=row.get(key);text="" if value is None else f"{value:.9g}" if isinstance(value,(float,np.floating)) else str(value)
                table.setItem(i,j,QTableWidgetItem(text))
        table.resizeColumnsToContents()

    def refresh(self,*_):
        if not self.records:return
        def render():
            raw=self.raw_loops();choice=self.loop_choice.currentData();raw=raw if not choice else [s for s in raw if s.loop==choice]
            rows=[]
            for s in raw:
                for i in range(len(s.frequency_hz)-1,-1,-1):
                    rows.append({"Loop":s.loop,"Channel":s.channel,"Frequency[Hz]":s.frequency_hz[i],"Magnitude[ratio]":s.magnitude_ratio[i],
                        "Phase_Shift[rad]":s.phase_rad[i],"Impedance[Ohms]":s.impedance_recorded_ohm[i] if np.isfinite(s.impedance_recorded_ohm[i]) else None,
                        "Recomputed |Z|[Ohms]":abs(s.impedance_ohm[i]),"TimeStamp[Sec]":s.elapsed_s[i]})
            self.raw_rows=rows;self.fill_table(self.raw_table,rows)
            loops=self.visible_raw_loops();s=self.selected_spectrum();self.plot.raw_loops=loops
            self.metadata.setText(f"Current resistor: {s.current_resistor_ohm:g} Ω · {len(loops)} included loop(s) · k = {self.cell_constant() or 'unknown'} cm")
            self.draw_spectra(s,loops)
            self.fit=None
            for name in ('kk_result','debye_result','hw_result','series_rows','single_rows'):
                if hasattr(self,name):delattr(self,name)
            for chart in (self.model_chart,self.kk_chart,self.debye_chart,self.hw_chart):chart.axes();chart.finish()
            self.details.clear()
        self.guard(render)

    def draw_spectra(self,s,loops):
        quantity=self.quantity.currentText()
        axes=self.plot.axes(1 if quantity=="Nyquist" else 2)
        if quantity=="Nyquist":
            for loop in loops:axes[0].plot(loop.impedance_ohm.real,-loop.impedance_ohm.imag,".",alpha=.6)
            axes[0].plot(s.impedance_ohm.real,-s.impedance_ohm.imag,label="Selected spectrum");axes[0].set(xlabel="Z′ (Ω)",ylabel="−Z″ (Ω)")
        else:
            def values(spectrum):
                if quantity=="Complex conductivity":v=wf.sigma(spectrum,self.cell_constant());return v.real,v.imag
                if quantity=="Complex resistivity":
                    if self.cell_constant() is None:raise ValueError("Set k before plotting resistivity")
                    v=self.cell_constant()/100*spectrum.impedance_ohm;return v.real,-v.imag
                return abs(spectrum.impedance_ohm),-spectrum.phase_rad*1000
            labels={"Impedance + phase":("|Z| (Ω)","−phase (mrad)"),"Complex conductivity":("σ′ (S/m)","σ″ (S/m)"),"Complex resistivity":("ρ′ (Ω m)","−ρ″ (Ω m)")}[quantity]
            for i,ax in enumerate(axes):
                for loop in loops:ax.semilogx(loop.frequency_hz,values(loop)[i],".",alpha=.55,label=f"Raw loop {loop.loop}")
                ax.semilogx(s.frequency_hz,values(s)[i],color="#1d4ed8",label="Selected / mean");ax.set(xlabel="Frequency (Hz)",ylabel=labels[i])
        self.plot.finish()

    def apply_geometry(self):
        def apply():
            value=float(self.k_edit.text())
            if not np.isfinite(value) or value<=0:raise ValueError("k must be positive in cm")
            self.factors[self.channel.currentText()]=value;self.refresh()
        self.guard(apply)

    def seed_calibration(self):
        def seed():
            groups=self.channel_groups();self.calibration.setRowCount(len(groups))
            for row,group in enumerate(groups):
                s=mean_spectrum(group);i=np.argmin(abs(np.log(s.frequency_hz)));self.calibration.setItem(row,1,QTableWidgetItem(str(abs(s.impedance_ohm[i]))))
        self.guard(seed)

    def fit_calibration(self):
        def fit():
            pairs=[]
            for r in range(self.calibration.rowCount()):
                cells=[self.calibration.item(r,c) for c in range(2)]
                if any(c is None or not c.text().strip() for c in cells):continue
                pairs.append([float(c.text()) for c in cells])
            if not pairs:raise ValueError("Enter calibration pairs")
            x,z=np.array(pairs).T;result=wf.calibrate(x,z);self.k_edit.setText(f"{result['k_cm']:.10g}");self.apply_geometry()
            ax=self.geometry_chart.axes()[0];ax.plot(x,result['conductance'],'o',label="Measured");ax.plot(x,result['predicted'],label="Through-origin fit");ax.set(xlabel="Fluid conductivity (S/m)",ylabel="Conductance (S)",title=f"k = {result['k_cm']:.6g} cm");self.geometry_chart.finish()
        self.guard(fit)

    def save_factors(self):
        path,_=QFileDialog.getSaveFileName(self,"Save channel factors","cell_constants.json","JSON (*.json)")
        if path:Path(path).write_text(json.dumps({"unit":"cm","factors":self.factors},indent=2))

    def load_factors(self):
        path,_=QFileDialog.getOpenFileName(self,"Load channel factors","","JSON (*.json)")
        if path:
            def load():
                payload=json.loads(Path(path).read_text())
                if payload.get("unit")!="cm":raise ValueError("Factor file must specify cm")
                factors={str(k):float(v) for k,v in payload['factors'].items()}
                if any(not np.isfinite(v) or v<=0 for v in factors.values()):raise ValueError("Invalid factor")
                self.factors.update(factors);self.channel_changed()
            self.guard(load)

    def start_work(self,work,done):
        if self.worker and self.worker.isRunning():return
        self.progress.show();self.statusBar().showMessage("Calculating… plots remain interactive")
        self.locked=self.findChildren(QPushButton)+self.findChildren(QComboBox)+self.findChildren(QLineEdit)+self.findChildren(QSpinBox)+self.findChildren(QDoubleSpinBox)+self.findChildren(QCheckBox)+[self.files]
        for control in self.locked:control.setEnabled(False)
        self.worker=AnalysisWorker(work,self);self.worker.result_ready.connect(done)
        self.worker.failed.connect(lambda error:QMessageBox.warning(self,"Analysis failed",error));self.worker.finished.connect(self.work_finished);self.worker.start()

    def work_finished(self):
        for control in self.locked:control.setEnabled(True)
        self.model_controls();self.progress.hide();self.statusBar().showMessage("Analysis finished")

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():event.ignore();self.statusBar().showMessage("Wait for analysis to finish before closing")
        else:event.accept()

    def check_quality(self):
        def run():
            s=self.selected_spectrum();qc=quality_check(s);self.show_quality(s,qc)
        self.guard(run)

    def show_quality(self,s,qc):
        self.kk_result=(s,qc);axes=self.kk_chart.axes(3);f=s.frequency_hz
        inside=(f>=qc.valid_range_hz[0])&(f<=qc.valid_range_hz[1]);flagged=np.isin(f,qc.outliers)
        for i,ax in enumerate(axes[:2]):
            for loop in self.visible_raw_loops():ax.semilogx(loop.frequency_hz,loop.impedance_ohm.real if i==0 else -loop.impedance_ohm.imag,'.',alpha=.4,label=f"Raw loop {loop.loop}")
            y=s.impedance_ohm.real if i==0 else -s.impedance_ohm.imag;fit=qc.model_impedance_ohm.real if i==0 else -qc.model_impedance_ohm.imag
            ax.semilogx(f,y,'o',ms=3,label="Checked spectrum");ax.semilogx(f,fit,'--',color='#e87916',label="KK reconstruction")
            ax.plot(f[flagged],y[flagged],'rx',ms=9,label="Flagged");ax.set_ylabel("Z′ (Ω)" if i==0 else "−Z″ (Ω)")
        axes[2].semilogx(f,qc.residual_pct.real,'o-',ms=3,label="Real residual");axes[2].semilogx(f,qc.residual_pct.imag,'s-',ms=3,label="Imaginary residual");axes[2].axhline(0,color='gray',lw=.8);axes[2].set_ylabel("Residual / |Z| (%)")
        for ax in axes:
            ax.axvspan(*qc.valid_range_hz,color='#22c55e',alpha=.09,label="Suggested band" if ax is axes[2] else None)
            if qc.valid_range_hz[0]>f.min():ax.axvspan(f.min(),qc.valid_range_hz[0],color='gray',alpha=.15)
            if qc.valid_range_hz[1]<f.max():ax.axvspan(qc.valid_range_hz[1],f.max(),color='gray',alpha=.15)
            for value in qc.outliers:ax.axvline(value,color='red',alpha=.3,lw=1)
            ax.set_xlabel("Frequency (Hz)")
        self.kk_chart.finish();self.kk_info.setText(f"KK status: {'PASS' if qc.passed else 'REVIEW'} · Suggested band {qc.valid_range_hz[0]:.5g}–{qc.valid_range_hz[1]:.5g} Hz · Coverage {qc.coverage:.1%} · {len(qc.outliers)} flagged points · RMS {qc.rms_residual_pct:.4g}%. Green is a suggested band, not proof every point complies; red flags are excluded from fitting.")
        self.details.setPlainText(self.kk_info.text());self.tabs.setCurrentWidget(self.kk_page)

    def fit_job(self):
        s=self.selected_spectrum();family=self.family.currentText();order=self.order.value();automatic=self.automatic.isChecked();kk=self.kk_window.isChecked();k=self.cell_constant();dielectric=self.dielectric.isChecked()
        if family.startswith("Remote"):return lambda:wf.remote_fit(s,family.split()[-1],order,automatic,kk)
        if family=="Imaginary conductivity only":return lambda:wf.imaginary_fit(s,k)
        return lambda:wf.conductivity_fit(s,k,"Standard" if family=="Imaginary conductivity only" else family,dielectric,family=="Imaginary conductivity only")

    def fit_async(self):self.guard(lambda:self.start_work(self.fit_job(),self.show_fit))
    def fit_selected(self):self.guard(lambda:self.show_fit(self.fit_job()()))

    def show_fit(self,result):
        self.fit=result;self.draw_model(self.model_chart,result);self.fill_table(self.parameter_table,result['parameters'])
        summary=result['summary'];lines=[f"Selected: {summary['family']}"]
        for key in ('selected_order','bic','success','converged','parameters_at_bound','rmse_S_m','note'):
            if key in summary:lines.append(f"{key.replace('_',' ')}: {summary[key]}")
        if 'physical' in summary:lines.append(f"Physical checks: {summary['physical']}")
        if 'bounds' in summary:lines.append(f"Near a parameter bound: {summary['bounds'].get('any_at_bound')}")
        if 'candidates' in summary:
            lines.append("Candidate fits (same frequency window):")
            for candidate in summary['candidates']:lines.append(f"  {candidate.get('n',candidate.get('order'))} elements — BIC {candidate['bic']:.4g}")
        if 'excluded_frequencies' in summary:lines.append(f"Excluded frequencies: {summary['excluded_frequencies']}")
        self.details.setPlainText('\n'.join(lines));self.tabs.setCurrentWidget(self.model_page)

    def draw_model(self,chart,result):
        if result['domain']=='imaginary conductivity':
            axes=chart.axes(2);f=result['frequency'];points=result['fit_frequency']
            axes[0].semilogx(points,result['measured'].imag,'o',ms=3,label="Measured σ″")
            axes[0].semilogx(f,result['prediction'].imag,label="Composite")
            for j,c in enumerate(result['components']):axes[0].semilogx(f,c.imag,'--',label=f"Element {j+1}")
            axes[0].set_ylabel("σ″ (S/m)");axes[1].semilogx(points,result['measured'].imag-result['fitted_points'].imag,'.-');axes[1].set_ylabel("Residual (S/m)")
            for ax in axes:ax.set_xlabel("Frequency (Hz)")
            chart.finish();return
        axes=chart.axes(3);f=result['frequency'];points=result['fit_frequency'];y=result['measured'];prediction=result['prediction'];unit='Ω' if result['domain']=='impedance' else 'S/m'
        for i,ax in enumerate(axes[:2]):
            sign=-1 if i==1 and result['domain']=='impedance' else 1
            data=y.real if i==0 else sign*y.imag;model=prediction.real if i==0 else sign*prediction.imag
            ax.semilogx(points,data,'o',ms=3,label="Measured");ax.semilogx(f,model,color='#ea580c',lw=2,label="Composite")
            for j,component in enumerate(result['components']):ax.semilogx(f,component.real if i==0 else sign*component.imag,'--',color=['#16a34a','#7c3aed','#dc2626','#0891b2','#a16207','#db2777'][j%6],label=f"Element {j+1}")
            if result['components']:ax.axhline(result['baseline'] if i==0 else 0,color='gray',ls=':',label="Baseline")
            ax.set_ylabel(f"{'Real' if i==0 else '−Imaginary' if sign==-1 else 'Imaginary'} ({unit})")
        residual=(y-result['fitted_points'])/np.maximum(abs(y),1e-30)*100
        axes[2].semilogx(points,residual.real,'.-',label="Real");axes[2].semilogx(points,residual.imag,'.-',label="Imaginary");axes[2].axhline(0,color='gray',lw=.7);axes[2].set_ylabel("Residual (%)")
        for ax in axes:ax.set_xlabel("Frequency (Hz)")
        chart.finish()

    def run_debye(self):
        def start():
            s,k,n,reg,weight=self.selected_spectrum(),self.cell_constant(),self.bins.value(),self.regularization.value(),self.imag_weight.value()
            self.start_work(lambda:wf.debye(s,k,n,reg,weight),self.show_debye)
        self.guard(start)

    def show_debye(self,r):
        self.debye_result=r;axes=self.debye_chart.axes(3)
        for i,ax in enumerate(axes[:2]):
            ax.semilogx(r['frequency'],r['measured'].real if i==0 else r['measured'].imag,'o',ms=3,label="Measured")
            ax.semilogx(r['frequency'],r['prediction'].real if i==0 else r['prediction'].imag,label="Debye fit");ax.set(xlabel="Frequency (Hz)",ylabel="σ′ (S/m)" if i==0 else "σ″ (S/m)")
        axes[2].semilogx(r['tau'],r['strength'],'o-',ms=3);axes[2].set(xlabel="Relaxation time τ (s)",ylabel="Δσ per bin (S/m)")
        self.debye_info.setText(f"Converged: {r['success']} · Total chargeability: {r['chargeability']:.5g} · σ₀: {r['sigma0']:.5g} S/m · σ∞: {r['sigma_inf']:.5g} S/m · RMSE: {r['rmse']:.4g} S/m")
        self.debye_chart.finish()

    def run_hw(self):
        def start():
            s,k=self.selected_spectrum(),self.cell_constant()
            self.start_work(lambda:wf.conductivity_fit(s,k,"Halverson–Wait"),self.show_hw)
        self.guard(start)

    def show_hw(self,r):
        self.hw_result=r;self.draw_model(self.hw_chart,r);self.hw_details.setPlainText(json.dumps({"summary":r['summary'],"parameters":r['parameters']},indent=2,default=json_value))

    def extract_single(self):
        def extract():
            self.single_rows=wf.single_frequency(self.channel_groups(),self.single_f.value(),self.time_axis.currentText(),self.single_quantity.currentText(),self.cell_constant())
            if not self.single_rows:raise ValueError("Selected frequency falls outside all sweeps")
            self.fill_table(self.single_table,self.single_rows);self.single_trend=None;ax=self.single_chart.axes()[0]
            ax.plot([r['time_h'] for r in self.single_rows],[r['value'] for r in self.single_rows],'o-',label="Nearest measured frequency")
            ax.set(xlabel=f"{self.time_axis.currentText()} time (h)",ylabel=self.single_quantity.currentText());self.single_chart.finish()
        self.guard(extract)

    def fit_trend(self):
        def fit():
            if not hasattr(self,'single_rows'):raise ValueError("Extract points first")
            weights=[float(v) for v in self.weights.text().split(',')] if self.weights.text().strip() else None
            x,y=wf.trend([r['time_h'] for r in self.single_rows],[r['value'] for r in self.single_rows],self.trend_kind.currentText(),self.degree.value(),weights)
            self.single_trend=(x,y);self.single_chart.figure.axes[0].plot(x,y,label=self.trend_kind.currentText());self.single_chart.finish()
        self.guard(fit)

    def series_job(self):
        groups=self.channel_groups();k=self.cell_constant();order=self.order.value()
        def calculate():
            features=series_features(groups,k);fits=series_fits(groups,order);rows=[]
            for feature,fit,group in zip(features,fits,sorted(groups,key=lambda g:g[0].acquired_at)):
                qc=quality_check(mean_spectrum(group));element=fit.get('elements',[{}])[0]
                rows.append({"source":feature['source'],"acquired_at":feature['acquired_at'].isoformat(),"phase_at_1Hz_mrad":feature['phase_at_1hz_mrad'],
                    "phase_peak_mrad":feature['phase_peak_mrad'],"KK_passed":qc.passed,"KK_outliers":len(qc.outliers),"KK_min_Hz":qc.valid_range_hz[0],"KK_max_Hz":qc.valid_range_hz[1],
                    "fit_ok":fit['ok'],"order":fit.get('n_elements'),"tau1_s":element.get('tau_s'),"tau1_resolved":element.get('tau_resolved'),"error":fit.get('error','')})
            return rows,reproducibility(fits)
        return calculate

    def series_async(self):self.guard(lambda:self.start_work(self.series_job(),self.show_series))
    def analyze_series(self):self.guard(lambda:self.show_series(self.series_job()()))
    def show_series(self,result):
        self.series_rows,scatter=result;self.fill_table(self.series_table,self.series_rows);self.series_details.setPlainText("Series reproducibility\n"+json.dumps(scatter,indent=2,default=json_value));self.details.setPlainText(self.series_details.toPlainText());self.tabs.setCurrentWidget(self.series_page)

    def save_rows(self,rows,suggested):
        if not rows:raise ValueError("No results to export")
        path,_=QFileDialog.getSaveFileName(self,"Export CSV",suggested,"CSV (*.csv)")
        if not path:return None
        with open(path,'w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return Path(path)

    def export_raw(self):self.guard(lambda:self.save_rows(self.raw_rows,"raw_measurements.csv"))
    def export_series(self):self.guard(lambda:self.save_rows(self.series_rows,"series_analysis.csv"))
    def export_spectrum(self):
        def export():
            s=self.selected_spectrum();k=self.cell_constant();values=wf.sigma(s,k) if k or s.provided_conductivity_s_m is not None else None
            rows=[{"frequency_hz":float(f),"z_real_ohm":float(z.real),"z_imag_ohm":float(z.imag),"phase_rad":float(np.angle(z)),"k_cm":k,
                   "sigma_real_S_m":float(values[i].real) if values is not None else None,"sigma_imag_S_m":float(values[i].imag) if values is not None else None} for i,(f,z) in enumerate(zip(s.frequency_hz,s.impedance_ohm))]
            self.save_rows(rows,"processed_spectrum.csv")
        self.guard(export)

    def export_kk(self):
        def export():
            s,qc=self.kk_result;lo,hi=qc.valid_range_hz
            rows=[{"frequency_hz":float(f),"raw_real_ohm":float(z.real),"raw_imag_ohm":float(z.imag),"KK_real_ohm":float(m.real),"KK_imag_ohm":float(m.imag),
                   "residual_real_pct":float(r.real),"residual_imag_pct":float(r.imag),"in_suggested_band":bool(lo<=f<=hi),"outlier":bool(f in qc.outliers)}
                  for f,z,m,r in zip(s.frequency_hz,s.impedance_ohm,qc.model_impedance_ohm,qc.residual_pct)]
            self.save_rows(rows,"KK_quality.csv")
        self.guard(export)

    def export_model(self,result=None,name="cole_cole"):
        if isinstance(result,bool) or result is None:result=self.fit
        def export():
            if not result:raise ValueError("Fit a model first")
            rows=[]
            for i,f in enumerate(result['frequency']):
                z=result['prediction'][i];row={"frequency_hz":float(f),"composite_real":float(z.real),"composite_imag":float(z.imag),"domain":result['domain'],"baseline":float(result['baseline'])}
                for j,component in enumerate(result['components']):row.update({f"element{j+1}_real":float(component[i].real),f"element{j+1}_imag":float(component[i].imag)})
                rows.append(row)
            path=self.save_rows(rows,name+".csv")
            if path:path.with_suffix('.json').write_text(json.dumps({"parameters":result['parameters'],"summary":result['summary']},indent=2,default=json_value))
        self.guard(export)

    def export_debye(self):
        def export():
            r=self.debye_result;path=self.save_rows([{"tau_s":float(t),"strength_S_m":float(v)} for t,v in zip(r['tau'],r['strength'])],"debye_distribution.csv")
            if path:
                with path.with_name(path.stem+'_fit.csv').open('w',newline='') as stream:
                    writer=csv.writer(stream);writer.writerow(['frequency_hz','measured_real_S_m','measured_imag_S_m','fit_real_S_m','fit_imag_S_m'])
                    writer.writerows((f,y.real,y.imag,p.real,p.imag) for f,y,p in zip(r['frequency'],r['measured'],r['prediction']))
                path.with_suffix('.json').write_text(json.dumps({k:v for k,v in r.items() if not isinstance(v,np.ndarray)},indent=2,default=json_value))
        self.guard(export)

    def export_single(self):
        def export():
            path=self.save_rows(self.single_rows,"single_frequency.csv")
            if path and self.single_trend is not None:
                with path.with_name(path.stem+'_trend.csv').open('w',newline='') as stream:
                    writer=csv.writer(stream);writer.writerow(['time_h','trend']);writer.writerows(zip(*self.single_trend))
        self.guard(export)


def main():
    application=QApplication(sys.argv)
    if not QFontDatabase.families():QFontDatabase.addApplicationFont(r"C:\Windows\Fonts\segoeui.ttf")
    application.setFont(QFont("Segoe UI",10));application.setStyle("Fusion")
    window=StudioWindow();window.show()
    if len(sys.argv)>1:window.load_paths(sys.argv[1:])
    return application.exec()

if __name__=="__main__":raise SystemExit(main())
