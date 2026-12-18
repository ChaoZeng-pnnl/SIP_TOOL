"""Run reproducible KK screening and representative RQ fits on Zenodo PSIP data."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from sipy_next.data import read_psip
from sipy_next.analysis import quality_check, fit_cole_cole, spectral_features

ROOT = Path(__file__).parent
DATA = ROOT / "downloads"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

report = {
    "dataset": "Saneiyan et al. 2024, Zenodo 10.5281/zenodo.10969304",
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "disclaimer": "KK is screening, not proof of physical validity. RQ fits are exploratory and may be non-unique.",
    "files": [],
}
kk_rows = []

for path in sorted(DATA.glob("*.csv")):
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    spectra = read_psip(path)
    started = time.perf_counter()
    qualities = []
    for s in spectra:
        t0 = time.perf_counter()
        q = quality_check(s)
        qualities.append(q)
        kk_rows.append({
            "file": path.name, "loop": s.loop,
            "elapsed_mid_s": float(np.mean(s.elapsed_s)),
            "n_frequency": len(s.frequency_hz), "kk_passed": q.passed,
            "outlier_count": len(q.outliers),
            "outlier_frequency_hz": ";".join(f"{x:.8g}" for x in q.outliers),
            "suggested_low_hz": q.valid_range_hz[0],
            "suggested_high_hz": q.valid_range_hz[1],
            "coverage_fraction": q.coverage,
            "rms_residual_pct": q.rms_residual_pct,
            "kk_runtime_s": time.perf_counter() - t0,
        })
    kk_elapsed = time.perf_counter() - started
    # Use the first measurement, preserving its complete 61-point spectrum.
    sample = spectra[0]
    fit_started = time.perf_counter()
    try:
        fit = fit_cole_cole(sample, max_elements=2, use_kk_window=True)
        fit_summary = {
            "ok": True, "order": fit["n_elements"], "bic": fit["bic"],
            "physical": fit["physical"]["is_physical"],
            "at_bound": fit["at_bound"]["any_at_bound"],
            "r_inf_ohm": fit["r_inf_ohm"],
            "elements": fit["elements"],
        }
    except Exception as exc:
        fit_summary = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    fit_elapsed = time.perf_counter() - fit_started
    row = {
        "file": path.name, "sha256": file_hash, "bytes": path.stat().st_size,
        "spectrum_count": len(spectra), "frequency_points": len(sample.frequency_hz),
        "frequency_min_hz": float(sample.frequency_hz[0]),
        "frequency_max_hz": float(sample.frequency_hz[-1]),
        "elapsed_start_s": float(min(np.min(s.elapsed_s) for s in spectra)),
        "elapsed_end_s": float(max(np.max(s.elapsed_s) for s in spectra)),
        "kk_pass_count": sum(q.passed for q in qualities),
        "kk_fail_count": sum(not q.passed for q in qualities),
        "kk_outlier_point_count": sum(len(q.outliers) for q in qualities),
        "kk_runtime_s_all_spectra": kk_elapsed,
        "representative_first_spectrum_features": spectral_features(sample),
        "representative_rq_fit": fit_summary,
        "representative_fit_runtime_s": fit_elapsed,
    }
    report["files"].append(row)
    print(f"{path.name}: KK {row['kk_pass_count']}/{len(spectra)} pass, "
          f"fit={'ok' if fit_summary['ok'] else 'failed'}, "
          f"KK {kk_elapsed:.2f}s, fit {fit_elapsed:.2f}s", flush=True)

(OUT / "public_dataset_validation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
with (OUT / "public_dataset_kk_screening.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(kk_rows[0]))
    writer.writeheader()
    writer.writerows(kk_rows)
print(f"Wrote results to {OUT}")
