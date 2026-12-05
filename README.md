# Stage-aware modeling of spontaneous report content for ranking drugs by DILIrank liver-injury concern: a retrospective evaluation

Version: 2026.12.03-r1. Analysis code, fitted models, and derived data for the accompanying manuscript.

This repository accompanies “Stage-aware modeling of spontaneous report content for ranking drugs by DILIrank liver-injury concern: a retrospective evaluation.” Development: 812 drugs; locked, non-overlapping target: 264 drugs; features: 196 (core 3, disproportionality 6, dynamics 94, context 70, phenotype 23). The primary model is the five-model source-trained CatBoost ensemble `catboost_full_d5`.

## Install and reproduce (PowerShell)

Tested on CPython 3.13.8, Windows x64. Use Python 3.13 for the pinned environment; Python 3.11 support is not claimed. Start in the extracted release directory. No virtual-environment activation is necessary.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe reproduce.py --out run-output-1
```

Choose a new output directory on each run. The entry point rebuilds both feature matrices from bundled aggregate panels, runs five native CatBoost models, compares predictions with the frozen label-blind checkpoint, replays the original EM sensitivity, recomputes target RPS and review yields, and runs the companion metrics/264-drug/24-exchange export. Inputs are preserved. Expected RPS 0.1709543344885125; Top-10/20/40 hits 9/16/27; review size for 50% recall 35. This is saved-model reproduction, not a fresh full benchmark fit.

## Model development and analyses

`02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2/scripts/` contains all 15 current analysis scripts, including matrix assembly, model comparison, reduced-feature confirmation, ablation, two-stage ladder, temporal prediction, external validation, cross-organ analysis, interpretation, and the later 1,076-drug application refit. `work/cohort_812_264_101_pipeline_benchmark_v1/scripts/` contains the 101-pipeline run and its analysis. Supporting local imports and derived external/temporal inputs are bundled.

For training, install `requirements-full.lock`. This records the original full model environment, including XGBoost, LightGBM, EBM, TabPFN and PyTorch. A clean installation of the core lock was tested; a clean full heavy-model install and rerun of all training candidates were not performed for this release. TabPFN additionally needs compatible model weights and any provider access required by its installed version; model weights are not redistributed here.

Run training only in a separate working copy: the original scientific scripts write their own `outputs` paths. From that copy's root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-full.lock
.\.venv\Scripts\python.exe 02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2/scripts/run_model_benchmark.py screen
.\.venv\Scripts\python.exe 02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2/scripts/run_model_benchmark.py evaluate
.\.venv\Scripts\python.exe 02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_101_pipeline_benchmark_v1/scripts/run_101_pipeline_benchmark.py
.\.venv\Scripts\python.exe 02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_101_pipeline_benchmark_v1/scripts/analyze_101_pipeline_results.py
```

The 101-pipeline benchmark is supportive and does not replace the locked primary winner. Full training is computationally expensive. Keep the original frozen outputs to distinguish numerical replay from newly fitted results.

## Model roles and S3

`source_selected_model.joblib` is the primary source-only evaluation ensemble. `models/*.cbm` are equivalent native exports, avoiding Python pickle class/import coupling. `models/metadata.json` preserves ordered features, temperature, source prior and estimated target prior. Load joblib artifacts only from trusted sources; their Candidate class was originally serialized in the training script's main module.

`source_reduced_selected_model.joblib` is a separate feature-reduction sensitivity. `final_application_model_1076.joblib` was fitted after evaluation on the combined 1,076 drugs and MUST NOT be used to reproduce the locked 264-drug evaluation.

S3 prevalence shift uses unlabeled temperature-scaled target predictions plus the source prior, with shrinkage 50. It does not use observed target class proportions. Reproduction preserves the original per-iteration clipping to [1e-10, 1] and normalization. Estimated prior is 0.4676258936/0.2479667215/0.2844073849. Target-label cross-fitting is a different, label-dependent sensitivity. Labels are necessarily used for evaluation metrics and their confidence intervals.

## Inputs and boundaries

Bundled aggregate snapshot and context panels allow all 196 features to be rebuilt without report-level data. Frozen matrices, source OOF predictions, target checkpoints, primary/sensitivity models, SHAP, external derived tables, and 101-pipeline outputs preserve the current analysis. `companion/` contains the analysis inputs and scripts for the later-upgrade experiment, all-drug evidence export, and eight-drug reporting analysis.

Raw rebuilding requires separately obtained official quarterly FAERS archives, the normalized FAERS SQLite database and the source/target mapping databases; these large report-level databases are not bundled. Source manifests and ingestion/helper scripts are provided. Snapshot rebuilding uses `build_snapshot_panels.py --snapshot all`, `repair_target_reactions.py`, `extract_report_context.py`, then `build_feature_matrices.py`, in that order, after raw dependencies have been recreated at the documented project paths. The reaction repair requires full quarterly REAC files. This raw route was not rerun as part of packaging. Consult `docs/raw_inputs.md` for paths and scope.

Original code in this repository is open source under the [MIT License](LICENSE). Third-party public or restricted raw data and software remain subject to the original providers' terms; see [LICENSE_STATUS.md](LICENSE_STATUS.md).

## Peer-review revision (R1) analyses and figures

See the [R1 reproduction guide](revision_r1/README.md) for the manuscript crosswalk, analysis inputs and figure dependencies. From the repository root, use fresh output directories:

```powershell
.\.venv\Scripts\python.exe reproduce.py --out run-output-1
.\.venv\Scripts\python.exe revision_r1\verify_r1_release.py --out run-r1-check
```
