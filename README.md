# HanRiver V14 | Research reproducibility package 1.1.0

Companion software for **A domain-sensitive computational framework for satellite-derived river-water change: Spatiotemporal validation and reporting-extent decomposition** (Han River, Vietnam, 2016–2025).

This is a packaging update, not a new scientific experiment. The 22 Python files in `source/` are unchanged, as verified against the two archived run manifests. The portable launcher, archive checks and selected-result verification scripts are new utilities.

## Contents

- `source/SHAN/` (12 original Python files): fixed SONGHAN study domain.
- `source/Unified/` (10 original Python files): wider image domain.
- `audit/`: original configurations, environment records, checksums and run manifests.
- `scripts/`: path-independent launcher, checksum verification and independent recalculation from archived OOF predictions and endpoint masks.
- `docs/`: reproduction instructions, figure/table data guide, reference recovery provenance and preflight report.
- `tests/`: source-integrity tests. `requirements.txt` and `.python-version` record the original environment; `requirements-preflight.txt` records the environment tested during packaging.

## Quick start (Linux)

The companion version 1.1.0 dataset is identified in the current manuscript by [10.5281/zenodo.25006496](https://doi.org/10.5281/zenodo.25006496). The depositor confirmed access to the [Zenodo record](https://zenodo.org/records/25006496) on 2026-12-11. Anonymous public file access, published version metadata, and data licensing have not yet been independently verified. Download the matching version 1.1.0 data ZIP from that record when accessible and extract it to `../HanRiver_data`. Verify the archive before use. Do not substitute data from another version.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_archive.py --data ../HanRiver_data
python -m unittest discover -s tests -v
python scripts/check_results.py --data ../HanRiver_data --output outputs/verification
python scripts/run_pipeline.py --data ../HanRiver_data --scope SHAN --output outputs/SHAN
python scripts/run_pipeline.py --data ../HanRiver_data --scope Unified --output outputs/Unified
```

The launcher defaults to `CHECK_ONLY`, so no training is performed. For an intentional full execution, add `--mode FULL` and use a separate output directory. The launcher resolves data paths at runtime without requiring Google Drive, writes a new portable configuration and records actual package versions. It does not overwrite original run configurations or results. See [reproduction guide](docs/REPRODUCIBILITY.md).

## Verification completed

Both original source snapshots passed `CHECK_ONLY` in a separate Linux environment (Python 3.13.5; selected packages differ from the original). All 10 annual CSV–GeoTIFF pairs matched; 4,160 retained point–years and 120 feasible crossed folds were verified in each preflight. The recovered 4,325 source point–years match the exact original input SHA-256 in both runs. Independent calculations on archived OOF predictions and masks recovered annual macro ROC-AUC 0.9451 (AWEI_nsh), annual water F1 0.8773 (six-band logistic), 21/22 local-loss mapping rules, CatBoost −22.77 ha locally and +3.42 ha across the wider domain, the +25.47/+0.72 ha decomposition and the −4.14/+1.35 ha values at 300/600 m. These are checks of existing outputs, not new model fits or independent field validation.

## Limitations and citation

The full original GEE preprocessing workflow and original manuscript-specific figure/postprocessing scripts are not archived here. The new result-checking code recovers selected headline statistics; exact recreation of all publication figures and full end-to-end rerunning in the recorded environment have not been demonstrated. Archived mapped water changes are not independently surveyed channel changes. See `docs/REPRODUCIBILITY.md` and `docs/FIGURE_DATA.md`.

Use the permanent commit URL for the exact software snapshot and cite the specific Zenodo data version after verification. See [citation and availability](docs/CITATION.md) and [software citation metadata](CITATION.cff). The scientific source snapshots, experimental configurations and results are unchanged.

## License

The repository software is distributed under the [MIT License](LICENSE), as authorized by the rights holder. External dependencies remain subject to their respective licenses. The companion research dataset is governed separately by the license specified on its Zenodo record; the MIT License does not relicense that dataset.
