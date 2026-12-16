"""Application-facing quality, fitting, and series analysis."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .data import Spectrum, conductivity_us_cm, mean_spectrum
from .vendor.sip_kk import run_kk_test
from .vendor.sip_analysis import (
    assess_series_bound_proximity,
    conductivity_components_us_cm,
    extract_rq_parameters,
    phase_shift_mrad,
    physical_bounds,
    select_direct_cole_cole_model,
    series_parameter_uncertainties,
)


@dataclass
class QualityResult:
    passed: bool
    outliers: list[float]
    valid_range_hz: tuple[float, float]
    coverage: float
    rms_residual_pct: float
    model_impedance_ohm: np.ndarray
    residual_pct: np.ndarray


def quality_check(spectrum: Spectrum) -> QualityResult:
    freq, z = spectrum.frequency_hz, spectrum.impedance_ohm
    # The remote default (12 basis functions/decade) has more coefficients than
    # observations in a 31-point PSIP sweep and interpolates even gross outliers.
    result = run_kk_test(freq, z, basis_ppd=2)
    f_low, f_high = result.f_lim
    full_decades = np.log10(freq[-1] / freq[0])
    coverage = np.log10(f_high / f_low) / full_decades if full_decades > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.abs(result.residuals) ** 2)))
    return QualityResult(len(result.outlier_index) == 0 and coverage > 0.9,
                         [float(freq[i]) for i in result.outlier_index],
                         (float(f_low), float(f_high)), float(coverage), rms,
                         result.z_model, result.residuals)


def fit_cole_cole(spectrum: Spectrum, max_elements: int = 3, use_kk_window: bool = True) -> dict:
    """Select the simplest physical RQ model within two BIC units of the best."""
    freq, z = spectrum.frequency_hz, spectrum.impedance_ohm
    quality = quality_check(spectrum)
    if use_kk_window:
        low, high = quality.valid_range_hz
        selected = (freq >= low) & (freq <= high)
        selected &= ~np.isin(freq, quality.outliers)
        freq, z = freq[selected], z[selected]
    supported = min(max_elements, len(freq) // 4)
    if supported < 1:
        raise ValueError("Too few frequencies remain for a Cole–Cole fit")
    winner, candidates = select_direct_cole_cole_model(freq, z, max_elements=supported)
    model = winner["model"]
    bounds = assess_series_bound_proximity(model, physical_bounds(freq, z, winner["n_elements"]))
    uncertainties = series_parameter_uncertainties(model)
    elements = extract_rq_parameters(model)
    return {
        "n_elements": winner["n_elements"],
        "r_inf_ohm": float(model.r_inf),
        "elements": [
            {"r_ohm": float(r), "tau_s": float(tau), "c": float(c),
             "r_std_ohm": float(uncertainties[i][0]) if uncertainties else None,
             "tau_std_s": float(uncertainties[i][1]) if uncertainties else None,
             "c_std": float(uncertainties[i][2]) if uncertainties else None,
             "tau_resolved": bool(uncertainties and np.isfinite(uncertainties[i][1])
                                  and uncertainties[i][1] / tau <= 0.5
                                  and freq[0] <= 1 / (2 * np.pi * tau) <= freq[-1])}
            for i, (r, tau, c) in enumerate(elements)
        ],
        "physical": winner["physics"],
        "at_bound": bounds,
        "bic": float(winner["metrics"]["bic"]),
        "candidates": [{"n_elements": c["n_elements"],
                        "bic": float(c["metrics"]["bic"]) if c["metrics"] else None,
                        "physical": c["physics"]["is_physical"],
                        "error": c.get("error")} for c in candidates],
        "fit_frequency_hz": freq,
        "fit_impedance_ohm": model.predict_z(freq),
        "kk": quality,
    }


def spectral_features(spectrum: Spectrum, cell_constant_cm: float | None = None) -> dict:
    freq, z = spectrum.frequency_hz, spectrum.impedance_ohm
    phase = phase_shift_mrad(z)
    peak = int(np.argmax(phase)) if np.any(phase > 0) else None
    result = {"phase_peak_mrad": float(phase[peak]) if peak is not None else None,
              "phase_peak_hz": float(freq[peak]) if peak is not None else None,
              "phase_at_1hz_mrad": float(np.interp(0, np.log10(freq), phase)) if freq[0] <= 1 <= freq[-1] else None,
              "conductivity": None}
    if cell_constant_cm is not None:
        sigma = conductivity_us_cm(z, cell_constant_cm)
        real, imag = conductivity_components_us_cm(z, 1 / cell_constant_cm)
        result["conductivity"] = {
            "real_low_us_cm": float(real[0]),
            "real_high_us_cm": float(real[-1]),
            "imag_peak_us_cm": float(np.max(imag)),
            "imag_peak_hz": float(freq[np.argmax(imag)]),
            "at_1hz_us_cm": complex(np.interp(0, np.log10(freq), sigma.real),
                                    np.interp(0, np.log10(freq), sigma.imag)) if freq[0] <= 1 <= freq[-1] else None,
        }
    return result


def series_features(groups: list[list[Spectrum]], cell_constant_cm: float | None = None) -> list[dict]:
    rows = []
    for loops in sorted(groups, key=lambda group: group[0].acquired_at):
        spectrum = mean_spectrum(loops)
        values = spectral_features(spectrum, cell_constant_cm)
        rows.append({"source": spectrum.source.name, "acquired_at": spectrum.acquired_at,
                     "n_loops": len(loops), **values})
    return rows


def series_fits(groups: list[list[Spectrum]], max_elements: int = 2) -> list[dict]:
    """Fit each dated run independently, retaining failures as visible rows."""
    rows = []
    for loops in sorted(groups, key=lambda group: group[0].acquired_at):
        spectrum = mean_spectrum(loops)
        row = {"source": spectrum.source.name, "acquired_at": spectrum.acquired_at}
        try:
            result = fit_cole_cole(spectrum, max_elements=max_elements)
            row.update({"ok": True, "n_elements": result["n_elements"],
                        "bic": result["bic"], "r_inf_ohm": result["r_inf_ohm"],
                        "elements": result["elements"],
                        "kk_passed": result["kk"].passed,
                        "kk_outliers": len(result["kk"].outliers),
                        "physical": result["physical"]["is_physical"],
                        "at_bound": result["at_bound"]["any_at_bound"]})
        except Exception as exc:
            row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        rows.append(row)
    return rows


def reproducibility(fit_rows: list[dict]) -> dict:
    """Describe between-run scatter, including exclusions and interpretation."""
    included, excluded = [], []
    orders = [row["n_elements"] for row in fit_rows if row.get("ok")]
    common_order = min(set(orders), key=lambda n: (-orders.count(n), n)) if orders else None
    for row in fit_rows:
        if (not row.get("ok") or not row.get("physical") or row.get("at_bound")
                or not row.get("elements") or row.get("n_elements") != common_order):
            excluded.append(row["source"])
            continue
        element = row["elements"][0]
        tau, tau_std = element["tau_s"], element["tau_std_s"]
        if not element["tau_resolved"] or tau_std is None:
            excluded.append(row["source"])
        else:
            included.append((row, element))
    if len(included) < 2:
        return {"n_included": len(included), "excluded": excluded,
                "warning": "At least two reliable fits are needed to estimate scatter."}
    values = np.array([entry["tau_s"] for _, entry in included])
    fit_errors = np.array([entry["tau_std_s"] for _, entry in included])
    widths = np.array([entry["c"] for _, entry in included])
    charges = np.array([sum(el["r_ohm"] for el in row["elements"]) /
                        (row["r_inf_ohm"] + sum(el["r_ohm"] for el in row["elements"]))
                        for row, _ in included])
    return {"n_included": len(included), "excluded": excluded,
            "consistent_model_order": common_order,
            "tau_median_s": float(np.median(values)),
            "tau_between_run_std_s": float(np.std(values, ddof=1)),
            "tau_median_fit_std_s": float(np.median(fit_errors)),
            "c_between_run_std": float(np.std(widths, ddof=1)),
            "chargeability_between_run_std": float(np.std(charges, ddof=1)),
            "warning": "Between-run scatter may include real sample change; use stable replicates to measure repeatability."}
