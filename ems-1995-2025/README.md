# Han River environmental modelling and software reproducibility package

**Study period: 1995–2025.** This package accompanies the EMS manuscript with 13 main figures, 7 main tables, and supplementary material. It is distinct from the 2016–2025 study on the repository's `main` branch. Do not reuse the DOI of that study.

## Quick start

Download the companion data ZIP (Zenodo deposit pending), extract its `data` directory outside the code directory, and use a separate output directory. Use Python 3.13.5 with the replay environment recorded in `replay_environment.json` if available; the original training notebook recorded Python 3.11. A new virtual environment is recommended.

```sh
python -m pip install -r requirements-replay.txt
python reproduce.py --data /path/to/data --output /path/to/replay --dpi-test 140 --formats png
```

For publication graphics, omit `--dpi-test 140`; the plotting module uses its publication DPI settings. The 21 analytical plots were tested at 140 DPI. Figures 1 and 2 are preserved artwork, not new reconstructions. The wrapper maps legacy numbers to the current 13 main and 10 supplementary figure identifiers. Original table CSV transcriptions and original figure objects are in the data archive. Numerical replays are separately identified.

For numerical verification only:

```sh
python reproduce.py --data /path/to/data --output /path/to/replay --skip-plots
```

Add `--additional` to replay the archived supplemental numerical scripts (including reference transects and scenario sensitivity). These supplemental scripts retain their earlier output names.

## Full training and annual mapping (not rerun in this packaging session)

`train_and_map.py` is a portable adaptation of the archived original notebook, retaining scientific settings and computational cells. Use the original package versions in `requirements-recorded.txt` and the full environment freeze included in the data archive. The following shell commands require an empty output directory and the original input file structure; no Google Drive mount is required.

```sh
export HANRIVER_INPUT_DIR=/path/to/data/inputs
export HANRIVER_OUTPUT_DIR=/path/to/new_training_output
python train_and_map.py
```

The available predictors are preprocessed Landsat/terrain composites; the original Google Earth Engine preprocessing/export source is not included. The historical score replay uses archived probabilities at reference points, not independently regenerated scores from all raw imagery. Some optional inputs for independent transitions were not available, and a complete model refit has not been tested. No independent transition labels or values have been synthesized. Treat the archived outputs as the authoritative numerical record, not as evidence of a successful new fit. Loading the archived joblib model requires trusting its source and a compatible Python environment.

## Files and provenance

- `train_and_map.py`: original model workflow adapted for local paths.
- `verify_results.py`: independent calculations from archived masks, scenarios, OOF predictions and historical reference points.
- `plot_figures.py`: analytical figure generator, retaining legacy numbering internally.
- `reproduce.py`: entry point with manuscript figure mapping and optional supplemental replay.
- `archived_analyze.py`, `archived_scenarios.py`: archived supplemental analysis routines adapted to explicit input/output paths.
- `requirements-recorded.txt`, `requirements-replay.txt`, `replay_environment.json`: original and replay dependencies, kept distinct.
- `verification.json`, `figure_run_status.csv`: actual replay evidence, not a full-refit claim.

The data archive includes 28 predictor rasters, balanced training labels, geographic inputs, 7,686 historical reference records, 28 classified masks, 60 scenarios over each of the 28 years, original evaluation tables/predictions, supplemental analysis tables, and all 23 manuscript figures and 23 Word tables (including unnumbered tables). Original training CSV and study geometry hashes match the archived provenance. Predictor sizes match the original inventory; historical content hashes were not recorded for predictors. Reference data were reduced to the columns required for scientific replay; row order and scientific fields were retained. Personal Drive paths were removed from published metadata. Check SHA256SUMS.txt in the data archive before running the code.

## Interpretation and limitations

The numerical checks verify 378 year pairs, 60 scenario balances over seven intervals, support masks, eight pooled OOF methods, 112 annual historical probability scores, and the 7,640 valid historical map classifications. Results are mapped water changes on stated observation supports; they are not a demonstrated physical bank/channel displacement. Reproducibility does not replace independent validation of gain and loss. Source code is English; legacy data fields and filenames are preserved for traceability.

The companion data DOI must be added here only after the actual EMS data deposit is published. The data license and contributor metadata must be confirmed by the depositor. The repository's software license does not establish redistribution rights for third-party input data.
