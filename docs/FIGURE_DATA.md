# Data-to-manuscript guide

Paths below are relative to the extracted companion data archive, not to the software repository. `run_outputs/SHAN/` and `run_outputs/Unified/` mirror the selected original run directory structure. `manuscript_tables/` holds 3 main and 10 supplementary tables, transcribed at the displayed rounding (not a replacement for full-precision exports). The source of each archived file is listed in `provenance/source_output_inventory.csv`.

| Manuscript result | Evidence in the data package | Coverage |
| --- | --- | --- |
| Fig. 1, Table 1 and Fig. S1: study area and samples | `data/boundary/`, `data/reference/`, `data/samples/`, `run_outputs/SHAN/00_Audit/Input_QA_by_year.csv`, `Study_area_reference_counts_by_year.csv` | Inputs and count audit |
| Figs. 2–3: framework and spatial holdouts | `audit/*/Effective_config.json`, `run_outputs/SHAN/00_Audit/Spatial_design_preflight.csv`, `Crossed_fold_membership.csv`, `Crossed_design_preflight.csv` | Design records; conceptual figure not regenerated |
| Figs. 4–5, Table 2, Table S6: mapped areas and domain effects | both `05_Planform/` directories; `endpoint_masks/` and `derived/headline_checks.json` | Original pairwise and annual tables, CatBoost decomposition independently recalculated |
| Fig. 6, Table S10: reporting distance | `endpoint_masks/Unified/`, `results/SHAN/Study_area_native_grid.tif`, `derived/reporting_distance_recomputed.csv` | All five selected rules, six distances independently recalculated |
| Fig. 7: recurrence | both `05_Planform/` outputs | Annual/fixed-support summaries available; complete recurrence raster not included |
| Fig. 8, Tables S4/S7: agreement and connectivity | both `04_River_GIS/` and `05_Planform/` CSVs | Selected numerical exports; not all original comparison rasters |
| Figs. 9–11, Table 3, Tables S2/S3: annual validation | `run_outputs/SHAN/02_Accuracy/`, `SONGHAN_OOF_subset/`, `derived/annual_metrics_recomputed.csv`, `macro_metrics_comparison.csv` | Original OOF, metrics, bootstrap and independent macro comparison |
| Figs. 12–13, Table S9: crossed validation | `run_outputs/SHAN/09_Temporal_Transfer/Crossed/` | Original four designs, OOF and metrics |
| Fig. 14, Table S5: SHAP | `run_outputs/SHAN/06_SHAP/` | Original per-year importance and signed contributions |
| Figs. S2–S6, Tables S1/S8: robustness and validation | `02_Accuracy/`, `08_Spatial_Error/`, `09_Temporal_Transfer/`, `11_Spatial_CV_Maps/`, `12_Ablation/` under SHAN | Original tables, where present; complete original figure scripts not included |

The new verification script does not claim to recreate the exact original publication figure layouts. All numbers in the manuscript tables retain the manuscript's original reported rounding. See the provenance manifest for actual archive member names.
