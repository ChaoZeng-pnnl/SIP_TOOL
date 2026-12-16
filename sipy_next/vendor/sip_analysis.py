"""SIP spectral analysis: Cole-Cole fitting helpers and spectral observables.

Adapted from Legacy-code/DRT/sip_drt_analysis.py:
  - All matplotlib / plotting code removed (no display needed in headless Docker).
  - print_* / run_* / main / test-case / synthetic-data helpers removed.
  - Only computation functions required by the MCP tools are retained.
  - Imports updated to use the local src.drt package.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .sip_kk import run_kk_test
from .sip_models import (
    SeriesColeColeModel, fit_series_cole_cole,
    PeltonColeColeModel, PeltonCCElement, fit_pelton_cole_cole,
    SeriesHNModel, HNElementModel, fit_series_hn,
)


# ---------------------------------------------------------------------------
# Unit conversion helpers
# ---------------------------------------------------------------------------

def impedance_to_admittance(z):
    z = np.asarray(z, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(z != 0, 1.0 / z, np.nan + 1j * np.nan)


def phase_shift_mrad(z):
    """Phase shift in the conductivity sign convention (positive), in mrad."""
    return -np.angle(z) * 1e3


def conductivity_from_impedance(z, geometric_factor_cm_inv):
    """Convert impedance to complex conductivity in S/cm."""
    return geometric_factor_cm_inv * impedance_to_admittance(z)


def conductivity_components_us_cm(z, geometric_factor_cm_inv):
    """Return (sigma_real, sigma_imag) in uS/cm."""
    sigma = conductivity_from_impedance(z, geometric_factor_cm_inv)
    return np.real(sigma) * 1e6, np.imag(sigma) * 1e6


def sort_spectrum(freq, z):
    """Return (freq, z) sorted by ascending frequency."""
    sort_index = np.argsort(freq)
    return np.asarray(freq)[sort_index], np.asarray(z)[sort_index]


# ---------------------------------------------------------------------------
# Initial guess and bounds construction
# ---------------------------------------------------------------------------

def detect_relaxation_tau_candidates(freq, z, max_candidates=6):
    """Estimate plausible relaxation times from raw-spectrum peak structure."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    sort_index = np.argsort(freq)
    freq = freq[sort_index]
    z = z[sort_index]

    y = impedance_to_admittance(z)
    phase = phase_shift_mrad(z)
    observables = [
        np.maximum(np.imag(y), 0),
        np.maximum(phase, 0),
        np.abs(np.imag(z)),
    ]

    tau_candidates = []
    for obs in observables:
        if np.allclose(obs, obs[0]):
            continue
        prominence = max(np.nanstd(obs) * 0.2, np.nanmax(obs) * 0.03, 1e-12)
        peaks, info = signal.find_peaks(obs, prominence=prominence)
        if peaks.size == 0:
            continue
        prominences = info.get("prominences", np.ones_like(peaks))
        order = np.argsort(prominences)[::-1]
        for idx in peaks[order]:
            tau_candidates.append(1 / (2 * np.pi * freq[idx]))

    if not tau_candidates:
        return np.array([], dtype=float)

    tau_candidates = np.array(sorted(set(np.round(tau_candidates, 12))))
    if tau_candidates.size > max_candidates:
        tau_candidates = tau_candidates[:max_candidates]
    return tau_candidates


def initial_cole_cole_guess(freq, z, n_elements):
    """Deterministic initial guess for a direct series Cole-Cole fit."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    sort_index = np.argsort(freq)
    freq = freq[sort_index]
    z = z[sort_index]

    r0_guess = max(float(np.min(z.real)), 1e-6)
    rp_guess = max(float(np.max(z.real) - r0_guess), 1e-6)
    element_r_guess = max(rp_guess / max(n_elements, 1), 1e-6)
    tau_min = 1 / (2 * np.pi * np.max(freq))
    tau_max = 1 / (2 * np.pi * np.min(freq))
    tau_guess = np.geomspace(tau_min, tau_max, n_elements)

    init_values = [r0_guess]
    for i in range(n_elements):
        init_values.append(element_r_guess)
        init_values.append(np.log(tau_guess[i]))
        init_values.append(0.7)
    return np.asarray(init_values, dtype=float)


def physical_bounds(freq, z, n_elements):
    """Parameter bounds for physically meaningful Cole-Cole fits."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    r0_guess = max(float(np.min(z.real)), 1e-6)
    rp_guess = max(float(np.max(z.real) - r0_guess), 1e-6)
    r_upper = max(float(np.max(z.real)) * 10, rp_guess * 10, 1.0)
    tau_min = 1 / (2 * np.pi * np.max(freq)) / 100
    tau_max = 1 / (2 * np.pi * np.min(freq)) * 100
    lower = [0.0]
    upper = [r_upper]
    for _ in range(n_elements):
        lower.extend([0.0, np.log(tau_min), 0.05])
        upper.extend([r_upper, np.log(tau_max), 1.0])
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def generate_initial_guess_sets(freq, z, n_elements):
    """Create several physically plausible initial guesses for direct Cole-Cole fitting."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    sort_index = np.argsort(freq)
    freq = freq[sort_index]
    z = z[sort_index]

    r0_guess = max(float(np.min(z.real)), 1e-6)
    rp_guess = max(float(np.max(z.real) - r0_guess), 1e-6)
    tau_min = 1 / (2 * np.pi * np.max(freq))
    tau_max = 1 / (2 * np.pi * np.min(freq))
    geom_tau = np.geomspace(tau_min, tau_max, n_elements)

    peak_tau = detect_relaxation_tau_candidates(freq, z, max_candidates=max(2 * n_elements, 6))
    tau_sets = [geom_tau]
    if peak_tau.size > 0:
        selected = np.sort(peak_tau[:n_elements])
        if selected.size < n_elements:
            filler = np.geomspace(tau_min, tau_max, n_elements)
            selected = np.sort(
                np.concatenate((selected, filler[: n_elements - selected.size]))
            )
        tau_sets.append(selected)
        tau_sets.append(np.sort(np.geomspace(selected[0], selected[-1], n_elements)))
    tau_sets.append(np.geomspace(tau_min * 3, tau_max / 3, n_elements))

    resistance_patterns = [
        np.full(n_elements, rp_guess / max(n_elements, 1)),
        rp_guess * np.geomspace(1.5, 0.5, n_elements) / np.sum(np.geomspace(1.5, 0.5, n_elements)),
        rp_guess * np.geomspace(0.5, 1.5, n_elements) / np.sum(np.geomspace(0.5, 1.5, n_elements)),
    ]
    beta_patterns = [
        np.full(n_elements, 0.7),
        np.linspace(0.85, 0.55, n_elements),
        np.linspace(0.6, 0.9, n_elements),
    ]

    guesses = []
    for tau_guess in tau_sets:
        tau_guess = np.clip(np.asarray(tau_guess, dtype=float), tau_min / 100, tau_max * 100)
        for r_guess in resistance_patterns:
            for beta_guess in beta_patterns:
                init_values = [r0_guess]
                for i in range(n_elements):
                    init_values.append(max(float(r_guess[i]), 1e-6))
                    init_values.append(np.log(tau_guess[i]))
                    init_values.append(float(np.clip(beta_guess[i], 0.05, 1.0)))
                guesses.append(np.asarray(init_values, dtype=float))
    return guesses


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def evaluate_model_fit(freq, z_data, model: SeriesColeColeModel):
    """Calculate residual metrics for a fitted discrete model."""
    z_fit = model.predict_z(freq)
    residual = z_data - z_fit
    residual_concat = np.concatenate((residual.real, residual.imag))
    rss = float(np.sum(residual_concat ** 2))
    n_data = residual_concat.size
    k_params = len(model.parameter_values)
    rss_per_point = rss / max(n_data, 1)
    if rss <= 0:
        aic = float("-inf")
        bic = float("-inf")
    else:
        aic = n_data * np.log(rss / n_data) + 2 * k_params
        bic = n_data * np.log(rss / n_data) + k_params * np.log(n_data)
    return {
        "z_fit": z_fit,
        "rss": rss,
        "rss_per_point": rss_per_point,
        "aic": float(aic),
        "bic": float(bic),
        "n_data": int(n_data),
        "k_params": int(k_params),
    }


def assess_physical_admissibility(model: SeriesColeColeModel, tol=1e-9):
    """Check whether a fitted Cole-Cole model satisfies basic physical constraints."""
    issues = []
    r_inf = model.r_inf
    if not np.isfinite(r_inf) or r_inf <= tol:
        issues.append("R_inf <= 0")

    fitted_params = extract_rq_parameters(model)
    if not fitted_params:
        issues.append("no RQ elements")

    for i, (R, tau, c) in enumerate(fitted_params, start=1):
        if not np.isfinite(R) or R <= tol:
            issues.append(f"peak {i} has nonpositive R")
        if not np.isfinite(tau) or tau <= tol:
            issues.append(f"peak {i} has nonpositive tau")
        if not np.isfinite(c) or c <= tol or c > 1 + tol:
            issues.append(f"peak {i} has invalid c")

    return {"is_physical": len(issues) == 0, "issues": issues}


# ---------------------------------------------------------------------------
# Bound proximity
# ---------------------------------------------------------------------------
#
# assess_physical_admissibility above asks whether a fitted value lies inside the
# admissible range. That is not the same question as whether the optimizer came
# to rest *on* a bound, and the difference matters: c = 1.000 sits exactly on the
# upper bound set by physical_bounds, so it passes the admissibility check while
# being the clearest signal that the fit is unconstrained. The same is true of a
# Pelton chargeability of 1.000 and of R_inf collapsing onto its lower bound of 0.
#
# A parameter at a bound means the fit wanted to keep going and could not. It is
# an artifact of the optimization, not a property of the sample, and it must not
# be reported as a measurement.

# (label, transform, kind) per parameter slot. The transform maps the fitted value
# into the units a scientist reads -- tau is fitted as log(tau), reported in seconds.
#
# "kind" separates two pathologies that a single at-a-bound test would conflate:
#
#   shape -- c, alpha, beta, chargeability. Bounded on physical grounds to a tight
#            range (c is 0.05-1.0). Resting on that bound means the fit wanted
#            behaviour the parameterization forbids: the fit is unconstrained and
#            its parameters are not measurements.
#   scale -- R, R_inf, Z_dc, tau. Bounds are derived from the data and are wide
#            (R spans 0 to ~10x max|Z|). Resting on the *lower* bound means the
#            element contributes essentially nothing -- a degenerate element from
#            an over-specified model order. Real, worth reporting, but a different
#            problem with a different remedy (drop the element, not the fit).
_SERIES_ELEMENT_SPEC = (("R_ohm", None, "scale"), ("tau_s", np.exp, "scale"), ("c", None, "shape"))
_PELTON_ELEMENT_SPEC = (
    ("chargeability", None, "shape"),
    ("tau_s", np.exp, "scale"),
    ("c", None, "shape"),
)
_HN_ELEMENT_SPEC = (
    ("R_ohm", None, "scale"),
    ("tau_s", np.exp, "scale"),
    ("alpha", None, "shape"),
    ("beta", None, "shape"),
)


def _parameter_labels(model, head_label, element_spec):
    """Label every slot of ``model.parameter_values`` in order."""
    labels = [(head_label, None, "scale")]
    for element in model.elements:
        name = getattr(element, "name", None) or f"element{len(labels)}"
        labels.extend((f"{name}.{suffix}", fn, kind) for suffix, fn, kind in element_spec)
    return labels


def assess_bound_proximity(model, bounds, labels, rtol=1e-3):
    """Flag fitted parameters resting on their optimizer bounds.

    ``bounds`` is the ``(lower, upper)`` pair handed to the fitter, and
    ``model.parameter_values`` uses the identical slot ordering, so the two line
    up index for index. Proximity is judged relative to each parameter's own
    span, because the slots are not commensurate -- c spans 0.05–1.0 while R may
    span thousands of ohms.

    Returns ``{"any_at_bound": bool, "flags": [...]}``. Each flag records the
    parameter, the value in reported units, which edge it hit, and that edge's
    value, so a reader can see the pathology without re-deriving the bounds.
    """
    lower = np.asarray(bounds[0], dtype=float)
    upper = np.asarray(bounds[1], dtype=float)
    values = np.asarray(model.parameter_values, dtype=float)

    if not len(values) == len(lower) == len(upper) == len(labels):
        raise ValueError(
            "Bound-proximity check is misaligned: "
            f"{len(values)} fitted values, {len(lower)} lower bounds, "
            f"{len(upper)} upper bounds, {len(labels)} labels. "
            "parameter_values and physical_bounds must share a slot ordering."
        )

    flags = []
    for value, lo, hi, (label, transform, kind) in zip(values, lower, upper, labels):
        def report(v):
            return float(transform(v)) if transform is not None else float(v)

        if not np.isfinite(value):
            flags.append(
                {"parameter": label, "kind": kind, "value": None,
                 "edge": "non-finite", "bound": None}
            )
            continue

        span = hi - lo
        tol = rtol * span if np.isfinite(span) and span > 0 else rtol
        if value <= lo + tol:
            flags.append(
                {"parameter": label, "kind": kind, "value": report(value),
                 "edge": "lower", "bound": report(lo)}
            )
        elif value >= hi - tol:
            flags.append(
                {"parameter": label, "kind": kind, "value": report(value),
                 "edge": "upper", "bound": report(hi)}
            )

    return {
        "any_at_bound": bool(flags),
        "any_shape_at_bound": any(f["kind"] == "shape" for f in flags),
        "flags": flags,
    }


def assess_series_bound_proximity(model, bounds, rtol=1e-3):
    """Bound-proximity check for a series Cole-Cole (RQ) model."""
    return assess_bound_proximity(
        model, bounds, _parameter_labels(model, "R_inf", _SERIES_ELEMENT_SPEC), rtol
    )


def assess_pelton_bound_proximity(model, bounds, rtol=1e-3):
    """Bound-proximity check for a Pelton Cole-Cole model."""
    return assess_bound_proximity(
        model, bounds, _parameter_labels(model, "Z_dc_ohm", _PELTON_ELEMENT_SPEC), rtol
    )


def assess_hn_bound_proximity(model, bounds, rtol=1e-3):
    """Bound-proximity check for a series Havriliak-Negami model."""
    return assess_bound_proximity(
        model, bounds, _parameter_labels(model, "R_inf", _HN_ELEMENT_SPEC), rtol
    )


def extract_rq_parameters(model: SeriesColeColeModel):
    """Return [(R, tau, c), ...] for all RQ elements, sorted by tau."""
    params = []
    for name, etype in zip(model.element_names, model.element_types):
        if etype == "RQ":
            pvals = model.get_element_parameter_values(name)
            params.append((pvals[0], np.exp(pvals[1]), pvals[2]))
    params.sort(key=lambda x: x[1])
    return params


# ---------------------------------------------------------------------------
# Automatic model-order selection
# ---------------------------------------------------------------------------

def select_direct_cole_cole_model(freq, z, max_elements=4, seed=42, bic_tolerance=2.0):
    """Fit 1…max_elements Cole-Cole models and select the simplest strong model.

    'Simplest strong' means: within ``bic_tolerance`` BIC units of the global
    minimum, preferring fewer elements.
    """
    candidates = []
    for n_elements in range(1, max_elements + 1):
        init_guess_sets = generate_initial_guess_sets(freq, z, n_elements)
        bounds = physical_bounds(freq, z, n_elements)
        best_candidate = None
        last_error = None

        for guess_index, init_values in enumerate(init_guess_sets):
            try:
                model = fit_series_cole_cole(freq, z, n_elements, init_values, bounds)
                metrics = evaluate_model_fit(freq, z, model)
                physics = assess_physical_admissibility(model)
                candidate = {
                    "n_elements": n_elements,
                    "model": model,
                    "metrics": metrics,
                    "physics": physics,
                    "seed": seed + guess_index,
                }
                if best_candidate is None:
                    best_candidate = candidate
                else:
                    cur = best_candidate
                    if physics["is_physical"] and not cur["physics"]["is_physical"]:
                        best_candidate = candidate
                    elif physics["is_physical"] == cur["physics"]["is_physical"]:
                        if metrics["bic"] < cur["metrics"]["bic"]:
                            best_candidate = candidate
                last_error = None
            except Exception as exc:
                last_error = exc

        if best_candidate is not None:
            candidates.append(best_candidate)
        else:
            candidates.append(
                {
                    "n_elements": n_elements,
                    "model": None,
                    "metrics": None,
                    "physics": {"is_physical": False, "issues": ["fit failed"]},
                    "seed": None,
                    "error": str(last_error),
                }
            )

    valid_candidates = [c for c in candidates if c["metrics"] is not None]
    if not valid_candidates:
        raise RuntimeError("All direct Cole-Cole candidate fits failed")

    physical_candidates = [c for c in valid_candidates if c["physics"]["is_physical"]]
    pool = physical_candidates if physical_candidates else valid_candidates

    best_bic = min(c["metrics"]["bic"] for c in pool)
    acceptable = [c for c in pool if c["metrics"]["bic"] <= best_bic + bic_tolerance]
    selected = min(acceptable, key=lambda c: c["n_elements"])
    return selected, candidates


# ---------------------------------------------------------------------------
# Pelton Cole-Cole helpers
# ---------------------------------------------------------------------------

def pelton_physical_bounds(freq, z, n_elements):
    """Parameter bounds for a Pelton Cole-Cole fit."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    z_dc_upper = max(float(np.max(z.real)) * 20, 1.0)
    tau_min = 1 / (2 * np.pi * np.max(freq)) / 100
    tau_max = 1 / (2 * np.pi * np.min(freq)) * 100
    lower = [0.0]
    upper = [z_dc_upper]
    for _ in range(n_elements):
        lower.extend([0.0, np.log(tau_min), 0.05])
        upper.extend([1.0, np.log(tau_max), 1.0])
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def generate_pelton_guess_sets(freq, z, n_elements):
    """Multiple initial guesses for Pelton Cole-Cole fitting."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    sort_idx = np.argsort(freq)
    freq, z = freq[sort_idx], z[sort_idx]

    z_dc_guess = max(float(np.max(z.real)), 1e-6)
    tau_min = 1 / (2 * np.pi * np.max(freq))
    tau_max = 1 / (2 * np.pi * np.min(freq))
    geom_tau = np.geomspace(tau_min, tau_max, n_elements)

    peak_tau = detect_relaxation_tau_candidates(freq, z, max_candidates=max(2 * n_elements, 6))
    tau_sets = [geom_tau]
    if peak_tau.size > 0:
        selected = np.sort(peak_tau[:n_elements])
        if selected.size < n_elements:
            filler = np.geomspace(tau_min, tau_max, n_elements)
            selected = np.sort(np.concatenate((selected, filler[: n_elements - selected.size])))
        tau_sets.append(selected)

    m_per_element = min(0.1, 0.9 / max(n_elements, 1))
    m_patterns = [
        np.full(n_elements, m_per_element),
        np.linspace(m_per_element * 1.5, m_per_element * 0.5, n_elements),
    ]
    c_patterns = [np.full(n_elements, 0.5), np.full(n_elements, 0.7)]

    guesses = []
    for tau_guess in tau_sets:
        tau_guess = np.clip(tau_guess, tau_min / 100, tau_max * 100)
        for m_guess in m_patterns:
            for c_guess in c_patterns:
                init = [z_dc_guess]
                for i in range(n_elements):
                    init.extend([float(m_guess[i]), np.log(tau_guess[i]), float(c_guess[i])])
                guesses.append(np.asarray(init, dtype=float))
    return guesses


def assess_pelton_admissibility(model: PeltonColeColeModel, tol=1e-9):
    """Check physical constraints on a fitted Pelton Cole-Cole model."""
    issues = []
    if not np.isfinite(model.z_dc) or model.z_dc <= tol:
        issues.append("Z_dc <= 0")
    total_m = 0.0
    for el in model.elements:
        if not np.isfinite(el.chargeability) or el.chargeability <= tol:
            issues.append(f"{el.name}: chargeability <= 0")
        elif el.chargeability > 1.0 + tol:
            issues.append(f"{el.name}: chargeability > 1")
        else:
            total_m += el.chargeability
        if not np.isfinite(el.tau_s) or el.tau_s <= tol:
            issues.append(f"{el.name}: tau <= 0")
        if not np.isfinite(el.c) or el.c <= tol or el.c > 1.0 + tol:
            issues.append(f"{el.name}: invalid c exponent")
    if total_m > 1.0 + tol:
        issues.append(f"total chargeability {total_m:.3f} > 1")
    return {"is_physical": len(issues) == 0, "issues": issues}


def extract_pelton_parameters(model: PeltonColeColeModel):
    """Return [(chargeability, tau, c), ...] sorted by tau."""
    params = [(el.chargeability, el.tau_s, el.c) for el in model.elements]
    params.sort(key=lambda x: x[1])
    return params


# ---------------------------------------------------------------------------
# Havriliak-Negami helpers
# ---------------------------------------------------------------------------

def hn_physical_bounds(freq, z, n_elements):
    """Parameter bounds for a series HN fit."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    r0 = max(float(np.min(z.real)), 1e-6)
    rp = max(float(np.max(z.real)) - r0, 1e-6)
    r_upper = max(float(np.max(z.real)) * 10, rp * 10, 1.0)
    tau_min = 1 / (2 * np.pi * np.max(freq)) / 100
    tau_max = 1 / (2 * np.pi * np.min(freq)) * 100
    lower = [0.0]
    upper = [r_upper]
    for _ in range(n_elements):
        lower.extend([0.0, np.log(tau_min), 0.05, 0.05])
        upper.extend([r_upper, np.log(tau_max), 1.0, 1.0])
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def generate_hn_guess_sets(freq, z, n_elements):
    """Multiple initial guesses for HN fitting, seeded from Cole-Cole guesses."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    sort_idx = np.argsort(freq)
    freq, z = freq[sort_idx], z[sort_idx]

    r0 = max(float(np.min(z.real)), 1e-6)
    rp = max(float(np.max(z.real)) - r0, 1e-6)
    element_r = max(rp / max(n_elements, 1), 1e-6)
    tau_min = 1 / (2 * np.pi * np.max(freq))
    tau_max = 1 / (2 * np.pi * np.min(freq))
    geom_tau = np.geomspace(tau_min, tau_max, n_elements)

    peak_tau = detect_relaxation_tau_candidates(freq, z, max_candidates=max(2 * n_elements, 6))
    tau_sets = [geom_tau]
    if peak_tau.size > 0:
        selected = np.sort(peak_tau[:n_elements])
        if selected.size < n_elements:
            filler = np.geomspace(tau_min, tau_max, n_elements)
            selected = np.sort(np.concatenate((selected, filler[: n_elements - selected.size])))
        tau_sets.append(selected)

    # Try (alpha, beta) combos: start symmetric, bias toward Cole-Cole (beta=1),
    # and bias toward Cole-Davidson (alpha=1).
    ab_patterns = [
        (0.7, 0.7),   # general HN
        (0.8, 1.0),   # near Cole-Cole
        (1.0, 0.8),   # near Cole-Davidson
        (0.6, 0.9),
    ]

    guesses = []
    for tau_guess in tau_sets:
        tau_guess = np.clip(tau_guess, tau_min / 100, tau_max * 100)
        for alpha0, beta0 in ab_patterns:
            init = [r0]
            for i in range(n_elements):
                init.extend([element_r, np.log(tau_guess[i]), alpha0, beta0])
            guesses.append(np.asarray(init, dtype=float))
    return guesses


def assess_hn_admissibility(model: SeriesHNModel, tol=1e-9):
    """Check physical constraints on a fitted HN model."""
    issues = []
    if not np.isfinite(model.r_inf) or model.r_inf <= tol:
        issues.append("R_inf <= 0")
    for el in model.elements:
        if not np.isfinite(el.r_ohm) or el.r_ohm <= tol:
            issues.append(f"{el.name}: R <= 0")
        if not np.isfinite(el.tau_s) or el.tau_s <= tol:
            issues.append(f"{el.name}: tau <= 0")
        if not np.isfinite(el.alpha) or el.alpha <= tol or el.alpha > 1.0 + tol:
            issues.append(f"{el.name}: alpha out of (0, 1]")
        if not np.isfinite(el.beta) or el.beta <= tol or el.beta > 1.0 + tol:
            issues.append(f"{el.name}: beta out of (0, 1]")
    return {"is_physical": len(issues) == 0, "issues": issues}


def extract_hn_parameters(model: SeriesHNModel):
    """Return [(r, tau, alpha, beta), ...] sorted by tau."""
    params = [(el.r_ohm, el.tau_s, el.alpha, el.beta) for el in model.elements]
    params.sort(key=lambda x: x[1])
    return params


# ---------------------------------------------------------------------------
# Parameter uncertainties
# ---------------------------------------------------------------------------
# Reporting a fitted tau or m without an interval invites it to be read as a
# measurement. scipy's least_squares does not return a covariance, but the
# Jacobian at the solution is enough: cov = s^2 (J^T J)^-1 with
# s^2 = RSS / (n_residuals - n_params), inverted through the SVD so a
# rank-deficient (i.e. unidentifiable) fit is rejected rather than dressed in a
# plausible-looking number.

def parameter_standard_errors(model):
    """1-sigma standard errors for ``model.parameter_values``, slot for slot.

    Returns None when the fit result is missing, the problem has no degrees of
    freedom left, or the Jacobian is rank-deficient — all cases where an
    interval would be fiction rather than an estimate.
    """
    result = getattr(model, "fit_result", None)
    jac = getattr(result, "jac", None)
    residuals = getattr(result, "fun", None)
    if jac is None or residuals is None:
        return None

    jac = np.asarray(jac, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    if jac.ndim != 2:
        return None
    n_res, n_par = jac.shape
    dof = n_res - n_par
    if dof <= 0:
        return None

    try:
        _, singular, vt = np.linalg.svd(jac, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if singular.size == 0 or not np.all(np.isfinite(singular)):
        return None

    # A parameter the data cannot constrain shows up as a (near-)zero singular
    # value; the covariance is then unbounded and no error is reported.
    cutoff = np.finfo(float).eps * max(jac.shape) * singular[0]
    if np.any(singular <= cutoff):
        return None

    covariance = (vt.T / singular**2) @ vt
    variance = np.diag(covariance) * (float(residuals @ residuals) / dof)
    if not np.all(np.isfinite(variance)) or np.any(variance < 0):
        return None
    return np.sqrt(variance)


def _element_standard_errors(model, slots_per_element, tau_slot=1):
    """Per-element 1-sigma errors, sorted by tau to match the extract_* helpers.

    The tau slot is fitted as log(tau), so its error is converted back with the
    delta method: sigma_tau = tau * sigma_log_tau.
    """
    errors = parameter_standard_errors(model)
    if errors is None:
        return None

    taus = [getattr(el, "tau_s", None) or getattr(el, "tau", None) for el in model.elements]
    out = []
    for index, tau in enumerate(taus):
        start = 1 + index * slots_per_element          # slot 0 is the head scalar
        slot_errors = list(errors[start:start + slots_per_element])
        if len(slot_errors) != slots_per_element:
            return None
        slot_errors[tau_slot] = float(slot_errors[tau_slot]) * float(tau)
        out.append((float(tau), [float(e) for e in slot_errors]))

    out.sort(key=lambda pair: pair[0])
    return [errs for _, errs in out]


def pelton_parameter_uncertainties(model):
    """[(m_std, tau_std, c_std), ...] aligned with extract_pelton_parameters."""
    per_element = _element_standard_errors(model, slots_per_element=3)
    return None if per_element is None else [tuple(e) for e in per_element]


def series_parameter_uncertainties(model):
    """[(r_std, tau_std, c_std), ...] aligned with extract_rq_parameters."""
    per_element = _element_standard_errors(model, slots_per_element=3)
    return None if per_element is None else [tuple(e) for e in per_element]


def hn_parameter_uncertainties(model):
    """[(r_std, tau_std, alpha_std, beta_std), ...] aligned with extract_hn_parameters."""
    per_element = _element_standard_errors(model, slots_per_element=4)
    return None if per_element is None else [tuple(e) for e in per_element]
