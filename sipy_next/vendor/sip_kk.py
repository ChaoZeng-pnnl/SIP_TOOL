"""Kramers-Kronig linear consistency test for SIP impedance spectra.

Copied from Legacy-code/DRT/sip_kk.py — no changes required; no external
dependencies beyond numpy and scipy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


def complex_concat(z):
    z = np.asarray(z, dtype=complex)
    return np.concatenate((z.real, z.imag))


def robust_std(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return max(1.4826 * mad, 1e-12)


def rc_basis_impedance(freq, tau_grid):
    omega = 2 * np.pi * np.asarray(freq, dtype=float)
    return np.asarray([1.0 / (1.0 + 1j * omega * tau) for tau in tau_grid]).T


def fit_linear_kk(freq, z, tau_grid):
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    basis = rc_basis_impedance(freq, tau_grid)
    a_real = np.column_stack([np.ones(len(freq)), basis.real])
    a_imag = np.column_stack([np.zeros(len(freq)), basis.imag])
    a = np.vstack([a_real, a_imag])
    b = complex_concat(z)
    coef, *_ = np.linalg.lstsq(a, b, rcond=None)
    z_fit = coef[0] + basis @ coef[1:]
    return z_fit


def normalize_residuals(z_meas, z_pred):
    denom = np.maximum(np.abs(z_meas), 1e-12)
    return 100 * (z_meas - z_pred) / denom


def get_outliers(z_err_norm, n_iter=2, n_sigma=4.0, max_outliers=4):
    outlier_mask = np.zeros(len(z_err_norm), dtype=bool)
    for _ in range(n_iter):
        sample = complex_concat(z_err_norm[~outlier_mask])
        std = robust_std(sample)
        err_mag = np.abs(z_err_norm)
        candidate_mask = err_mag > n_sigma * std
        candidate_index = np.where(candidate_mask)[0]
        if candidate_index.size > max_outliers:
            keep = candidate_index[
                np.argsort(err_mag[candidate_index])[::-1][:max_outliers]
            ]
            outlier_mask = np.zeros(len(z_err_norm), dtype=bool)
            outlier_mask[keep] = True
        else:
            outlier_mask = candidate_mask
    return np.where(outlier_mask)[0]


def get_limits(f_fit, outlier_index, max_num_outliers=2):
    sort_index = np.argsort(f_fit)[::-1]
    f_fit = f_fit[sort_index]
    outlier_index = [sort_index.tolist().index(i) for i in outlier_index]

    is_outlier = np.zeros(len(f_fit))
    is_outlier[outlier_index] = 1
    badness = ndimage.uniform_filter1d(is_outlier, size=3)
    clean_index = np.where(badness == 0)[0]
    if clean_index.size == 0:
        return float(np.min(f_fit)), float(np.max(f_fit))

    i_left = clean_index[0]
    i_right = clean_index[-1]
    num_bad_inside = np.sum(is_outlier[i_left:i_right])
    if num_bad_inside > max_num_outliers:
        num_to_remove = num_bad_inside - max_num_outliers
        from_left = np.cumsum(is_outlier[i_left : i_right + 1])
        from_right = np.cumsum(is_outlier[i_left : i_right + 1][::-1])
        ll, rr = np.meshgrid(from_left, from_right)
        index = np.argwhere(ll + rr >= num_to_remove)
        r, l = index[np.argmin(np.sum(index, axis=1))]
        i_left += l
        i_right -= r

    if is_outlier[i_left] == 1:
        i_left = np.min(clean_index[clean_index >= i_left])
    if is_outlier[i_right] == 1:
        i_right = np.max(clean_index[clean_index <= i_right])
    return float(f_fit[i_right]), float(f_fit[i_left])


def trim_data(freq, z, f_min, f_max):
    mask = (freq >= f_min) & (freq <= f_max)
    return freq[mask], z[mask]


@dataclass
class KkResult:
    freq_fit: np.ndarray
    z_fit: np.ndarray
    z_model: np.ndarray
    residuals: np.ndarray
    outlier_index: np.ndarray
    f_lim: tuple
    freq_valid: np.ndarray
    z_valid: np.ndarray


def run_kk_test(freq, z, n_iter=2, basis_ppd=12):
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)
    tau_min = 1 / (2 * np.pi * np.max(freq)) / 10
    tau_max = 1 / (2 * np.pi * np.min(freq)) * 10
    decades = np.log10(tau_max) - np.log10(tau_min)
    n_tau = max(int(decades * basis_ppd), 12)
    tau_grid = np.logspace(np.log10(tau_min), np.log10(tau_max), n_tau)

    outlier_index = np.array([], dtype=int)
    z_model = fit_linear_kk(freq, z, tau_grid)
    residuals = normalize_residuals(z, z_model)
    for _ in range(n_iter):
        z_model = fit_linear_kk(freq, z, tau_grid)
        residuals = normalize_residuals(z, z_model)
        outlier_index = get_outliers(residuals, n_sigma=6.0, max_outliers=4)
        f_lim = get_limits(freq, outlier_index)
        freq_valid, z_valid = trim_data(freq, z, *f_lim)

    return KkResult(
        freq_fit=freq,
        z_fit=z,
        z_model=z_model,
        residuals=residuals,
        outlier_index=np.asarray(outlier_index, dtype=int),
        f_lim=f_lim,
        freq_valid=freq_valid,
        z_valid=z_valid,
    )
