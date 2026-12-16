"""Bootstrap for standard Python, the local runtime, and packaged builds."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

def self_test(arguments):
    """Exercise the packaged Qt window and analysis without showing a window."""
    if len(arguments) < 2:
        raise SystemExit("Usage: --self-test OUTPUT.json INPUT.csv [INPUT.csv ...]")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication, QMessageBox
    from studio import StudioWindow as MainWindow

    output = Path(arguments[0])
    def record(stage, **details):
        output.write_text(json.dumps({"stage": stage, **details}, indent=2), encoding="utf-8")
    record("starting")
    def fail_dialog(_parent, title, message, *args):
        raise RuntimeError(f"{title}: {message}")
    QMessageBox.warning = fail_dialog
    QMessageBox.information = fail_dialog
    qt = QApplication([])
    from PySide6.QtGui import QFontDatabase,QFont
    if not QFontDatabase.families():
        QFontDatabase.addApplicationFont(r"C:\Windows\Fonts\segoeui.ttf")
    qt.setFont(QFont("Segoe UI",10))
    window = MainWindow()
    window.show()
    qt.processEvents()
    record("window_created")
    window.load_paths(arguments[1:])
    raw_rows = window.raw_table.rowCount()
    raw_overlay_loops = len(window.plot.raw_loops)
    record("files_loaded", loaded_files=window.files.count(), raw_rows=raw_rows,
           raw_overlay_loops=raw_overlay_loops)
    if window.files.count() != len(arguments) - 1:
        raise RuntimeError("The UI did not load every requested spectrum")
    window.order.setValue(2)
    window.check_quality()
    record("quality_checked")
    qc_text = window.details.toPlainText()
    window.fit_selected()
    record("fit_checked")
    fit_text = window.details.toPlainText()
    window.analyze_series()
    record("series_checked")
    result = {"loaded_files": window.files.count(),
              "window_visible": window.isVisible(),
              "tabs": [window.tabs.tabText(i) for i in range(window.tabs.count())],
              "series_rows": window.series_table.rowCount(),
              "raw_rows": raw_rows,
              "raw_overlay_loops": raw_overlay_loops,
              "qc_shown": "KK status:" in qc_text,
              "fit_shown": "Selected" in fit_text,
              "series_shown": "Series reproducibility" in window.details.toPlainText()}
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    window.close()
    qt.quit()
    if not all((result["qc_shown"], result["fit_shown"], result["series_shown"],
                result["raw_rows"] > 0, result["raw_overlay_loops"] > 0)):
        raise RuntimeError("The packaged UI did not complete every analysis view")
    return 0

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        raise SystemExit(self_test(sys.argv[2:]))
    from studio import main
    raise SystemExit(main())
