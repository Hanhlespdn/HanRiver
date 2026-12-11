# Reproducing and verifying the HanRiver V14 workflow

## 1. Inputs and reference records

The depositor-supplied identifier for the companion version 1.1.0 data package is [10.5281/zenodo.25006496](https://doi.org/10.5281/zenodo.25006496). The depositor confirmed access to the record on 2026-12-11; anonymous public file access and published version metadata have not yet been independently verified. Obtain the matching version from the Zenodo record when accessible and check its integrity as described below. See [citation and availability](CITATION.md).

The 2016–2025 dataset contains ten Landsat-derived 30 m predictor composites (11 bands), corresponding annual training CSVs, the SONGHAN boundary shapefile, and the exact reference-point CSV. The selected source reference comprises 4,325 point–years; 4,160 survived GEE extraction and the common spectral support checks. The annual CSVs contain the retained records; do not replace the full reference CSV with their concatenation. `docs/reference_recovery.json` records the recovery of the exact bytes from the original 7,686-row source using the selected years. The recovered file matches both original `Run_manifest.json` hashes. The original preprocessing (GEE) script is not included.

## 2. Environment

The original experiments ran in Linux/Colab with Python 3.13.18; exact reported direct dependency versions are in `requirements.txt` and original environment audits. These files are not complete platform-specific lockfiles. The independent preflight used Python 3.13.5 and `requirements-preflight.txt`. No clean installation of the entire original pinned environment was performed; resolve version availability in your environment, and document any differences. The archived launcher uses `fcntl` and therefore requires a POSIX environment (Linux, Colab or WSL). Use trusted checkpoint files only; joblib can execute code during deserialization.

## 3. Integrity and preflight

After extracting the data ZIP, verify checksums with `python scripts/verify_archive.py --data PATH`. Verify the 22 original Python files with `python -m unittest discover -s tests -v`. The preflight commands in README invoke each original V14 implementation independently and validate labels, spatial grids, pixel alignment, common support and spatial fold feasibility. The portable launcher changes only location/runtime settings (`execution_mode`, `resume`, `resume_run`); original scientific configuration is retained. It records actual environment versions, not the archived environment as if it were current. Do not mix modules across SHAN and Unified.

## 4. Recalculate selected headline results without model fitting

Run `python scripts/check_results.py --data PATH --output NEW_DIR`. It computes equal-year mean annual ROC-AUC and water F1 from the original origin-averaged OOF scores and decisions (not deployment-map predictions), checks archived macro means, checks crossed evaluation counts, calculates the count of local-loss mapping rules excluding deployment aliases, and recomputes endpoint connected-water gain/loss and the reporting-extent decomposition from original 30 m masks. For distance sensitivity it applies the Euclidean distance transform to the native study mask and aggregates the same already-selected wider-domain components on common 2016–2025 support at 0, 150, 300, 600, 900 and 1,200 m. No model is fitted. The numerical outputs are written to a new directory.

## 5. Full rerun

After passing preflight, set `--mode FULL` with a new dedicated output directory for each scope. Full runs are computationally expensive; neither was repeated during packaging. New run signatures will differ because input locations and environment may differ; compare scientific configurations, sample IDs, held-out records, thresholds and metrics, rather than expecting identical run-directory names or signatures. Original CSV results remain archived separately. Predictions and results are conditional on original interpreted labels and data; not an independent field validation.

## 6. Known gaps

Original GEE composite-generation code and full original manuscript-specific postprocessing/figure code are not included. The package contains original result tables, OOF prediction records, SHAP tables, selected connected-water endpoint masks, transcribed manuscript tables and derived verification outputs. Not every original map raster or exact figure-generation dependency is included. The test results establish source/input integrity, feasibility and reproducibility of selected statistics from saved outputs, not full end-to-end or bitwise reproduction of all figures/models. The repository software is distributed under the [MIT License](../LICENSE). External dependencies retain their own licenses. Verify data licensing and creator metadata against the published dataset record.
