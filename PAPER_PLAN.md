# SIPNNL software paper and validation plan

## Working title

**SIPNNL: an open desktop application for spectral induced polarization data inspection, quality screening, and relaxation analysis**

## Central claim

SIPNNL combines a point-and-click workflow for importing and inspecting SIP spectra with model fitting, KK-based quality screening, relaxation analysis, and repeated-measurement summaries. The paper should establish what the software does, verify the numerical methods, and demonstrate its use on independent public datasets. Do not claim full numerical equivalence to SIPy Studio or that a KK pass proves physical validity.

## Questions the paper should answer

1. Can the application import and display common PSIP measurements without changing their measured values?
2. Do its model implementations recover known parameters on controlled synthetic spectra, and when are parameters not identifiable?
3. How do its KK residuals and suggested usable-frequency bands behave on clean and deliberately corrupted spectra?
4. Can it summarize independent SIP experiments with repeated measurements across time, treatments, instruments, or sample mixtures?
5. What are the runtime and practical limits on a documented computer?

## Manuscript outline

1. **Abstract:** need, software, main capabilities, validation design, and availability.
2. **Motivation:** why an accessible, reproducible desktop workflow is useful; distinguish SIPNNL from existing tools without unsupported superiority claims.
3. **Software description:** architecture, supported inputs and units, UI workflow, exported outputs, dependencies, operating systems, version and license.
4. **Methods:** impedance/conductivity conventions; geometry calibration; implemented conductivity and impedance models; automatic order selection; Debye regularization; KK screening heuristic; series analysis. State assumptions and fitting bounds explicitly.
5. **Verification and validation:** import fidelity; synthetic parameter recovery; model comparison; corruption/KK tests; independent public data demonstrations; reproducibility and timing.
6. **Use cases:** one controlled time-series dataset and one cross-instrument or composition dataset. Show raw spectra, KK reconstruction, fit components, residuals, and a derived trend.
7. **Limitations:** parameter non-uniqueness, frequency coverage, geometry and calibration needs, KK heuristic status, solver differences, and formats/settings not supported.
8. **Availability:** repository URL, release/version, DOI archive, license, citation, example data provenance, and reproducible commands.

## Validation matrix

| Test | Data | What it can support | What it cannot establish |
| --- | --- | --- | --- |
| Import and display fidelity | Saneiyan et al. public O&E PSIP CSVs | PSIP parsing, loops/channels, timestamp handling, raw-table/plot fidelity | Correct physical interpretation by itself |
| Repeated-measurement analysis | Saneiyan et al. microbial transport experiments | Time-series grouping, spectral trends, export workflow; compare experimental and control conditions as described by authors | Causal or biological conclusions beyond the original study |
| Instrument robustness | Martin et al. field comparison data | Handling spectra/results from multiple instruments and field measurements | Absolute inter-instrument accuracy without reconciling protocols and units |
| Controlled material variation | Leroy et al. clay mixture spectra | Fit stability and trends across controlled mixture compositions | Universal constitutive behavior |
| Parameter recovery | Synthetic spectra from documented equations | Bias, error, uncertainty coverage, model-order recovery under known noise and frequency windows | Recovery on every real sample |
| KK behavior | Synthetic RC spectra plus injected point/range corruption | Sensitivity, specificity, and frequency-band behavior against known perturbations | Proof that real spectra are causal/physical |
| Performance | Fixed machine and declared dataset sizes | Runtime and memory for import, plotting, fits, and batches | General speed claims across hardware |

## Minimum experiments and reporting

- **Synthetic recovery:** generate single- and multi-relaxation spectra across parameter grids, add several noise levels, repeat with reduced frequency coverage, and report median absolute parameter error, fit residuals, convergence/failure rate, and correct order-selection rate. Include poorly identifiable cases rather than hiding them.
- **KK screening:** label clean synthetic spectra and injected outliers before running the screen. Report point-level sensitivity and false-positive rate, plus usable-band precision/recall. Keep the suggested band separate from individual outlier flags.
- **Independent data:** cite dataset versions and DOIs. Preserve original data unchanged; record checksums and a manifest of selected files, channels, and loops. Document unit conversion, exclusions, and cell constants. Do not infer conductivity where geometry is unavailable.
- **Comparisons:** compare equations against independently calculated reference values and, if feasible, one established package on a small, documented subset using matching bounds and conventions. Treat solver differences as part of the result.
- **Performance:** benchmark cold and repeated runs on a named CPU/RAM/OS, using fixed files and settings. Record medians and spread, not one timing. Separate UI responsiveness from numerical completion time.
- **Reproducibility:** commit analysis scripts, locked dependency versions, parameter/configuration files, result tables, and figure-generation instructions. Archive each release and analysis snapshot with a DOI.

## Figures and tables

1. Workflow and software architecture diagram.
2. SIPNNL screenshot with a raw spectrum and data table.
3. KK raw-versus-reconstruction plot with flagged points and residuals.
4. Composite and individual relaxation curves with residuals.
5. Synthetic parameter-recovery plot against noise and frequency coverage.
6. Public-data time/composition trend with replicates and controls.
7. Validation table listing tests, datasets, versions, metrics, and limitations.
8. Performance plot separating import, fit, order selection, and batch analysis.

## Public data sources to assess

- Saneiyan et al. (2024), *Tracking microbial movement in saturated media with spectral induced polarization*, Zenodo DOI: [10.5281/zenodo.10969304](https://doi.org/10.5281/zenodo.10969304). The record describes five O&E PSIP CSVs, three experimental conditions, and measurements at three positions in a saturated column. Check metadata, license, and file structure before selecting a subset.
- Martin et al. (2021), *Spectral Induced Polarization field data sets for comparison between time and frequency domain*, Zenodo record [4419736](https://zenodo.org/records/4419736). Includes multiple instruments and field profiles; inspect folder-specific readmes and formats before using.
- Leroy et al. (2022), *Experimental characterization of transversal-heterogeneous clay mixtures by SIP*, Zenodo record [7057836](https://zenodo.org/records/7057836). Includes text spectra and reader/processing scripts; confirm units, geometry, and reuse terms.

## Work remaining before submission

- Resolve the project license and verify redistribution rights for vendored remote modules and bundled example data.
- Download and inspect the selected public datasets; record checksums and archive metadata, but avoid copying redistributed data into the code repository unless their licenses permit it.
- Add reproducible scripts that run SIPNNL's analysis functions over selected external data and produce paper tables/figures.
- Execute and archive validation results; replace planned outcomes with actual measured results.
- Confirm the paper's target venue and format, then adapt word count and citation style.
- Obtain author review of scientific assumptions, model equations, and interpretations before submission.
