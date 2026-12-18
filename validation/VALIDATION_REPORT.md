# Public dataset validation: initial results

## Scope

This run used Saneiyan et al.'s five openly available O&E PSIP CSV files (Zenodo DOI [10.5281/zenodo.10969304](https://doi.org/10.5281/zenodo.10969304)). The files contain 70 repeated spectra in total, each with 61 frequencies from 0.01 to 10,000 Hz. The measurements are sequential time-series loops; they were screened individually and never averaged across time.

The script `run_public_validation.py` records per-spectrum KK screening, suggested bands, outliers, runtimes, file SHA-256 hashes, software environment, and one exploratory two-element-maximum RQ fit per file. Raw downloads are in `downloads/`; machine-readable results are in `results/`.

## Observed results

| File / condition label | Spectra | KK passed | KK failed | Flagged frequency points |
| --- | ---: | ---: | ---: | ---: |
| BotMicOnlyExp_BG | 2 | 2 | 0 | 0 |
| BotMicOnlyExp_Mics | 23 | 5 | 18 | 51 |
| Microbes_and_Food | 22 | 8 | 14 | 52 |
| TopFoodOnlyExp_BG | 2 | 2 | 0 | 0 |
| TopFoodOnlyExp_Food | 21 | 17 | 4 | 19 |
| **Total** | **70** | **34** | **36** | **122** |

All five representative RQ fits returned numerical solutions. This does not mean they are trustworthy parameter estimates: all five have at least one relaxation parameter at or near a bound or unresolved under the software's uncertainty/frequency criteria. The fits are therefore evidence that the workflow executes, not evidence that the fitted model is unique or physically validated. The KK pass/fail pattern is an outcome of SIPNNL's current heuristic; without independently labeled valid/invalid real measurements it cannot be interpreted as accuracy or sensitivity.

The 70 KK evaluations completed in less than one second total on the recorded Windows environment. Representative RQ fits took approximately 3.6–12 seconds each. These timings are single-run exploratory measurements, not a performance benchmark; the fit search uses multiple starts and can vary.

## Interpretation and limits

- The PSIP parser handled all 5 files and 70 spectra. This is a positive import-compatibility result for this dataset and format.
- The two background files had all spectra pass the current KK screen; the three active-condition files had mixed results. Because the record does not provide independent per-frequency validity labels, this is descriptive only.
- Automatic RQ fitting ran on each representative spectrum, but bound hits and unresolved timescales make those parameter values unsuitable for substantive interpretation.
- The dataset metadata does not provide the sample cell constant needed for absolute conductivity calculations. The report therefore retains impedance-based fitting and phase features; it does not claim calibrated conductivity.
- This is one public dataset, one representative fit per file, no matched reference-solver comparison, and no perturbation-based KK sensitivity/specificity experiment. It is not full scientific validation.

## Reproduce

From the repository root, install `requirements.txt`, then run:

```powershell
python validation/inspect_public.py
python validation/run_public_validation.py
```

The source record is public on Zenodo. Verify its current license and citation metadata before redistributing the downloaded files. File hashes and run environment are recorded in `results/public_dataset_validation.json`.

