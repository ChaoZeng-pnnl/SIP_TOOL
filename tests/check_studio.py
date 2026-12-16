import os,sys,time,tempfile
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from PySide6.QtWidgets import QApplication,QMessageBox,QFileDialog
from PySide6.QtGui import QFontDatabase,QFont
from studio import StudioWindow
from sipy_next import workflows as wf
app=QApplication([]);QFontDatabase.addApplicationFont(r'C:\Windows\Fonts\segoeui.ttf');app.setFont(QFont('Segoe UI',10))
def fail(parent,title,message,*args):raise RuntimeError(f'{title}: {message}')
QMessageBox.warning=fail
w=StudioWindow();w.load_paths([str(p) for p in sorted((root/'examples').glob('*.csv'))]);w.order.setValue(2)
assert w.files.count()==3 and w.raw_table.rowCount()==108
assert [w.tabs.tabText(i) for i in range(6)]==['Import Data','Geometric Factor','Spectra','Single Frequency','Cole–Cole Fit','Debye Decomposition']
w.show();app.processEvents();w.check_quality();app.processEvents()
w.grab().save(str(root.parent/'outputs'/'SIPNNL_KK_preview.png'))
w.k_edit.setText('2.85');w.apply_geometry();s=w.selected_spectrum()
w.extract_single();w.fit_trend();assert len(w.single_rows)==9
w.fit_async();ticks=0;deadline=time.monotonic()+120
while w.worker.isRunning() and time.monotonic()<deadline:
    app.processEvents();time.sleep(.01);ticks+=1
app.processEvents();assert w.fit is not None and ticks>=1, (w.fit is not None,ticks)
w.grab().save(str(root.parent/'outputs'/'SIPNNL_Studio_preview.png'))
w.show_debye(wf.debye(s,2.85,30,.1));assert w.debye_result['success']
w.show_hw(wf.conductivity_fit(s,2.85,'Halverson–Wait'))
w.analyze_series();assert w.series_table.rowCount()==3
w.check_quality()
with tempfile.TemporaryDirectory() as folder:
    def output(*args):return str(Path(folder)/args[2]),'CSV'
    QFileDialog.getSaveFileName=output
    w.export_raw();w.export_spectrum();w.export_kk();w.export_model();w.export_debye();w.export_single();w.export_series()
    names={p.name for p in Path(folder).iterdir()}
    assert {'raw_measurements.csv','KK_quality.csv','cole_cole.json','debye_distribution_fit.csv','single_frequency_trend.csv','series_analysis.csv'}<=names,names
print(f'Studio UI and exports passed; {ticks} event cycles during background fit.')
w.close()
