"""Cole-Cole (ZARC / RQ) impedance models and fitting.

Copied from Legacy-code/DRT/sip_models.py — no changes required; no external
dependencies beyond numpy and scipy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.optimize import least_squares


def rq_impedance(freq, r, tau, c):
    omega = 2 * np.pi * np.asarray(freq, dtype=float)
    return r / (1 + (1j * omega * tau) ** c)


def rq_gamma(tau_grid, r, tau0, c):
    tau_grid = np.asarray(tau_grid, dtype=float)
    num = r * np.sin((1 - c) * np.pi)
    den = 2 * np.pi * (
        np.cosh(c * (np.log(tau_grid) - np.log(tau0))) - np.cos((1 - c) * np.pi)
    )
    return num / den


@dataclass
class ColeColeElement:
    name: str
    r: float
    tau: float
    c: float


@dataclass
class SeriesColeColeModel:
    r_inf: float
    elements: List[ColeColeElement]
    fit_result: object = None

    @property
    def element_names(self):
        return ["R0"] + [el.name for el in self.elements]

    @property
    def element_types(self):
        return ["R"] + ["RQ" for _ in self.elements]

    @property
    def parameter_values(self):
        values = [self.r_inf]
        for el in self.elements:
            values.extend([el.r, np.log(el.tau), el.c])
        return np.asarray(values, dtype=float)

    def get_element_parameter_values(self, element_name):
        if element_name == "R0":
            return np.asarray([self.r_inf], dtype=float)
        for el in self.elements:
            if el.name == element_name:
                return np.asarray([el.r, np.log(el.tau), el.c], dtype=float)
        raise ValueError(f"Unknown element {element_name}")

    def predict_element_z(self, element_name, freq):
        if element_name == "R0":
            return np.full_like(np.asarray(freq, dtype=float), self.r_inf, dtype=complex)
        for el in self.elements:
            if el.name == element_name:
                return rq_impedance(freq, el.r, el.tau, el.c)
        raise ValueError(f"Unknown element {element_name}")

    def predict_z(self, freq):
        z = np.full_like(np.asarray(freq, dtype=float), self.r_inf, dtype=complex)
        for el in self.elements:
            z += rq_impedance(freq, el.r, el.tau, el.c)
        return z

    def predict_element_drt(self, tau_grid, element_name):
        if element_name == "R0":
            return np.zeros_like(np.asarray(tau_grid, dtype=float))
        for el in self.elements:
            if el.name == element_name:
                return rq_gamma(tau_grid, el.r, el.tau, el.c)
        raise ValueError(f"Unknown element {element_name}")

    def predict_drt(self, tau_grid):
        gamma = np.zeros_like(np.asarray(tau_grid, dtype=float))
        for el in self.elements:
            gamma += rq_gamma(tau_grid, el.r, el.tau, el.c)
        return gamma


def fit_series_cole_cole(freq, z, n_elements, init_values, bounds, max_nfev=20000):
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)

    def unpack(x):
        r_inf = x[0]
        elements = []
        offset = 1
        for i in range(n_elements):
            r = x[offset]
            tau = np.exp(x[offset + 1])
            c = x[offset + 2]
            elements.append(ColeColeElement(f"RQ{i + 1}", r, tau, c))
            offset += 3
        return SeriesColeColeModel(r_inf=r_inf, elements=elements)

    def residuals(x):
        model = unpack(x)
        z_fit = model.predict_z(freq)
        err = z_fit - z
        return np.concatenate((err.real, err.imag))

    result = least_squares(
        residuals,
        np.asarray(init_values, dtype=float),
        bounds=bounds,
        max_nfev=max_nfev,
    )
    model = unpack(result.x)
    model.fit_result = result
    return model


# ---------------------------------------------------------------------------
# Pelton Cole-Cole model  (geophysical resistivity parameterization)
# ---------------------------------------------------------------------------
# Z(ω) = Z_dc · [1 − Σ mᵢ · (1 − 1/(1+(jωτᵢ)^cᵢ))]
# Equivalent to a constrained series-RQ circuit; chargeabilities mᵢ ∈ (0,1],
# Σmᵢ ≤ 1.  If a geometric factor K (cm⁻¹) is known, ρ₀ = Z_dc / K.

@dataclass
class PeltonCCElement:
    name: str
    chargeability: float   # mᵢ  (0, 1]
    tau_s: float           # relaxation time (s)
    c: float               # exponent (0, 1]


@dataclass
class PeltonColeColeModel:
    z_dc: float            # DC impedance (Ω)
    elements: List[PeltonCCElement]
    fit_result: object = None

    def predict_z(self, freq):
        omega = 2 * np.pi * np.asarray(freq, dtype=float)
        z = self.z_dc * (
            1.0 - sum(
                el.chargeability * (1.0 - 1.0 / (1.0 + (1j * omega * el.tau_s) ** el.c))
                for el in self.elements
            )
        )
        return z

    @property
    def parameter_values(self):
        vals = [self.z_dc]
        for el in self.elements:
            vals.extend([el.chargeability, np.log(el.tau_s), el.c])
        return np.asarray(vals, dtype=float)

    @property
    def total_chargeability(self):
        return sum(el.chargeability for el in self.elements)


def fit_pelton_cole_cole(freq, z, n_elements, init_values, bounds, max_nfev=20000):
    """Fit a Pelton Cole-Cole model in (Z_dc, m₁, log τ₁, c₁, …) parameterization."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)

    def unpack(x):
        z_dc = x[0]
        elements = []
        offset = 1
        for i in range(n_elements):
            m = x[offset]
            tau = np.exp(x[offset + 1])
            c = x[offset + 2]
            elements.append(PeltonCCElement(f"CC{i + 1}", m, tau, c))
            offset += 3
        return PeltonColeColeModel(z_dc=z_dc, elements=elements)

    def residuals(x):
        model = unpack(x)
        err = model.predict_z(freq) - z
        return np.concatenate((err.real, err.imag))

    result = least_squares(
        residuals,
        np.asarray(init_values, dtype=float),
        bounds=bounds,
        max_nfev=max_nfev,
    )
    model = unpack(result.x)
    model.fit_result = result
    return model


# ---------------------------------------------------------------------------
# Havriliak-Negami model  (two-exponent generalization of Cole-Cole)
# ---------------------------------------------------------------------------
# Z(ω) = R_inf + Σ Rᵢ / (1 + (jωτᵢ)^αᵢ)^βᵢ
# α=1, β=1 → Debye;  β=1 → Cole-Cole;  α=1 → Cole-Davidson;  general → HN.

@dataclass
class HNElementModel:
    name: str
    r_ohm: float
    tau_s: float
    alpha: float   # frequency exponent  (0, 1]
    beta: float    # shape exponent       (0, 1]


@dataclass
class SeriesHNModel:
    r_inf: float
    elements: List[HNElementModel]
    fit_result: object = None

    def predict_z(self, freq):
        omega = 2 * np.pi * np.asarray(freq, dtype=float)
        z = np.full_like(omega, self.r_inf, dtype=complex)
        for el in self.elements:
            z += el.r_ohm / (1.0 + (1j * omega * el.tau_s) ** el.alpha) ** el.beta
        return z

    @property
    def parameter_values(self):
        vals = [self.r_inf]
        for el in self.elements:
            vals.extend([el.r_ohm, np.log(el.tau_s), el.alpha, el.beta])
        return np.asarray(vals, dtype=float)


def fit_series_hn(freq, z, n_elements, init_values, bounds, max_nfev=20000):
    """Fit a series Havriliak-Negami model in (R_inf, R₁, log τ₁, α₁, β₁, …) parameterization."""
    freq = np.asarray(freq, dtype=float)
    z = np.asarray(z, dtype=complex)

    def unpack(x):
        r_inf = x[0]
        elements = []
        offset = 1
        for i in range(n_elements):
            r = x[offset]
            tau = np.exp(x[offset + 1])
            alpha = x[offset + 2]
            beta = x[offset + 3]
            elements.append(HNElementModel(f"HN{i + 1}", r, tau, alpha, beta))
            offset += 4
        return SeriesHNModel(r_inf=r_inf, elements=elements)

    def residuals(x):
        model = unpack(x)
        err = model.predict_z(freq) - z
        return np.concatenate((err.real, err.imag))

    result = least_squares(
        residuals,
        np.asarray(init_values, dtype=float),
        bounds=bounds,
        max_nfev=max_nfev,
    )
    model = unpack(result.x)
    model.fit_result = result
    return model
