# SIPNNL

Windows spectral induced polarization analysis with the SIPy Studio workflow and the remote Characterization-tool methods.

## Run

Open `dist_studio/SIPNNL/SIPNNL.exe`. Keep the entire folder, including `_internal`, together. The ZIP in `dist` contains the complete portable application and example measurements. No Python or original SIPy installation is required.

## Workflow and coverage

| Tab | Implemented features |
| --- | --- |
| Import Data | PSIP single/multiple channels, custom delimited CSV, skipped rows, resistor override, raw table, per-loop selection, CSV export |
| Geometric Factor | Per-channel k in cm, calibration against known fluid conductivity, factor save/load |
| Spectra | Raw points, mean curves, complex conductivity/resistivity, Nyquist, frequency limits, phase correction, optional noise filtering |
| Single Frequency | Nearest-frequency extraction, calendar/stacked/elapsed time, linear/polynomial/power/log/exponential trends, optional weights, Savitzky–Golay smoothing |
| Cole–Cole Fit | Original conductivity equations (Standard, Generalized, Pelton, Cole–Davidson), optional dielectric term; remote RQ/Pelton/HN multi-element fits, fixed/automatic BIC order, component/composite plots, residuals, uncertainty and physical checks; imaginary-conductivity fitting |
| Debye Decomposition | Nonnegative conductivity relaxation distribution, adjustable regularization and imaginary weight, fit/distribution/chargeability exports |
| Halverson–Wait | Conductivity model fit, parameter errors, bound flags, plots and export |
| KK Quality | Raw/reconstructed impedance, real/imaginary residuals, suggested band, outlier frequencies, CSV export |
| Series Analysis | Batch KK, spectral features, RQ fitting, failures per run, reproducibility summaries |

Plot toolbars provide zoom, pan, reset, and image saving. Fitting and series operations run in a background thread. Parameter and result exports use explicit units.

## Scientific conventions and limits

- Impedance from PSIP is current-resistor times magnitude-ratio with the recorded phase. Custom input uses its supplied impedance. Provided complex conductivity is preserved when no overriding cell constant is supplied.
- `rho[ohm cm] = k[cm] * Z[ohm]`; `sigma[S/m] = 100 / (k * Z)`. A calibration of conductance versus conductivity in S/m has slope k/100.
- KK is an RC-basis screening heuristic. Green shading denotes a suggested band, not proof that every point complies. Flagged frequencies inside that band remain flagged and are excluded when KK-filtered fitting is chosen. The basis is reduced to two functions per decade because the remote default overfits these short sweeps.
- The original model equations and major workflows are implemented, but identical numerical parity with every SIPy Studio GUI setting has not been established. Initial guesses, constrained solvers, Debye regularization, and exports differ. The interface does not replicate every original advanced parameter-bound control or proprietary project format.
- Debye is a regularized nonnegative conductivity decomposition; its relaxation distribution depends on the grid and regularization. Imaginary-only fitting cannot independently determine DC conductivity or chargeability.
- Between-run scatter can include real sample changes. Local solver standard errors are not measurement-repeatability estimates.

## Validation and source

`tests/test_studio_workflows.py` tests multi-channel/custom import, geometry, model equations and synthetic recovery, component sums, Debye positivity/recovery, imaginary relaxation recovery, and trends. `tests/test_workflow.py` retains the PSIP reference and corrupted-KK tests. `tests/check_studio.py` checks the UI workflows, background calculation, and exported artifacts. `run.py --self-test OUTPUT.json INPUT.csv ...` checks the packaged application.

The remote numerical modules under `sipy_next/vendor` originate from Characterization-tool commit `41399180fc923a52bda9f684fb167553613ad73f`. `workflows.py` supplies the local adapters and added workflows. The executable does not load the original SIPy application.

For a source installation use `requirements.txt` and `python run.py`. To rebuild, install `requirements-build.txt` into `.venv` and run `build_exe.ps1`. The spec excludes an unrelated Poppler ICU DLL that otherwise shadows Windows ICU and prevents Qt loading.
## Example data

The `test/` folder contains three PSIP CSV measurements used as example and test inputs:

- `20240828_col32_1mMNaCl.csv`
- `20240829_col32_1mMNaCl.csv`
- `20240911_col32_1mMNaCl.csv`

Import them together from **Import Data** to compare the dated measurements. The source data do not establish a calibrated cell constant, so impedance analysis is available before conductivity or resistivity calculations.
