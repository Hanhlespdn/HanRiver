# Han River domain-sensitive environmental modeling (V14)

Original Python source snapshots for the 2016–2025 Han River study, Vietnam.

## Implementations
- `source/SHAN/`: 12 original Python files; fixed SONGHAN reporting domain (HanRiver_V14_SHAN_20261205).
- `source/Unified/`: 10 original Python files; wider image reporting domain (HanRiver_V14_Unified_Q1_SCIE_20261204).

The original implementation evaluates 26 annual methods on 4,160 point–year records and 22 methods in crossed year–location validation designs. The 2016–2025 CatBoost mapped change was −22.77 ha locally and +3.42 ha in the wider domain. Mapped water extent is not independently surveyed physical channel change.

## Execution
The recorded Python version is 3.13.18 (Linux/Google Colaboratory). Install the recorded dependencies in requirements.txt, which is an environment inventory rather than a tested cross-platform lockfile. Use each source snapshot separately. The original runner accepts --config, --result, --assets and --environment-report. Update machine-specific input/output paths in a copy of the original configuration, preserving scientific parameters. Use CHECK_ONLY for preflight before a FULL run.

## Availability and limitations
This is a public source-code snapshot, not a complete validated replication package. Companion processed data and selected results are intended for a separate Zenodo deposit; no DOI has yet been assigned. The raw point-label CSV (N_2016_2025_GEE_UTF8.csv), complete Google Earth Engine preprocessing metadata, and manuscript-specific reporting-domain decomposition and figure-generation scripts are not included in the current archive. No model was rerun as part of archiving. Original source files are unmodified. Some historical local paths and Drive references remain in the archived source.

No new license is assigned; confirm reuse and redistribution permissions with the authors.
