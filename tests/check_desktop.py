import os
import sys
import time
from pathlib import Path
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontDatabase, QFont
from app import MainWindow
app = QApplication([])
QFontDatabase.addApplicationFont(r'C:\Windows\Fonts\segoeui.ttf')
app.setFont(QFont('Segoe UI', 10))
w = MainWindow()
w.load_paths([str(root / 'examples' / '20240829_col32_1mMNaCl.csv')])
w.order.setValue(2)
w.show()
w.fit_async()
ticks = 0
deadline = time.monotonic() + 60
while w.worker.isRunning() and time.monotonic() < deadline:
    app.processEvents()
    ticks += 1
    time.sleep(.01)
app.processEvents()
assert w.fit is not None and ticks > 1
f = w.fit['fit_frequency_hz']
parts = [el['r_ohm'] / (1 + (2j*np.pi*f*el['tau_s'])**el['c']) for el in w.fit['elements']]
assert np.allclose(w.fit['r_inf_ohm'] + np.sum(parts, axis=0), w.fit['fit_impedance_ohm'])
w.grab().save(str(root.parent / 'outputs' / 'sipy_next_components_preview.png'))
print(f'UI processed {ticks} event cycles during fitting; component sum matches composite.')
w.close()
