# Stage-aware modeling of spontaneous report content for ranking drugs by DILIrank liver-injury concern: a retrospective evaluation

Version: `2026.12.03-r1`. Analysis code, fitted models, figure scripts, and derived data for the accompanying manuscript.

This repository accompanies *"Stage-aware modeling of spontaneous report content for ranking drugs by DILIrank liver-injury concern: a retrospective evaluation."* Development cohort: 812 drugs; locked non-overlapping target cohort: 264 drugs; features: 196 (core 3, disproportionality 6, dynamics 94, context 70, phenotype 23). The primary model is the five-model source-trained CatBoost ensemble `catboost_full_d5`.

## Repository layout

- `reproduce.py`: One-command saved-model reproduction and drug-level evidence verification.
- `models/`: Native five-seed CatBoost exports (`source_model_1..5.cbm`) and `metadata.json`.
- `src/`: Core analysis codebase organized by pipeline stage:
  - `src/faers/`: FAERS archive ingestion, drug-identity mapping, IC025, and hepatic term definitions.
  - `src/cohort/`: Source (2015Q4) and target (2022Q4) identity and panel builders.
  - `src/modeling/`: Feature matrix assembly, 20-model comparison, reduced-feature confirmation, block ablation, two-stage ladder, temporal revision prediction, external validation, cross-organ portability, CatBoost SHAP interpretability, and 1,076-drug application refit.
  - `src/benchmark_101/`: Supportive 101-pipeline robustness benchmark.
  - `src/external/`: Japan JAN drug-name bridge builder.
  - `src/temporal_upgrade/`: Historical DILIrank upgrade experiment and protocol.
  - `src/evidence_export/`: Drug-level evidence exports, case-bridge builder, and deterministic check runner.
- `data/`: Bundled derived tables and frozen outputs (`modeling_outputs/`, `benchmark_101_outputs/`, `external_outputs/`, `cohort_panels/`, `temporal_upgrade_outputs/`, `evidence_exports/`, `supplementary_tables/`, `reference/`).
- `configs/`: Prespecified FAERS manifests, hepatic term-set XML, and configuration contracts.
- `revision_r1/`: Peer-review revision (R1) analyses, figure reproduction scripts, figure source data, and offline release verifier (`verify_r1_release.py`). See [revision_r1/README.md](revision_r1/README.md) and [revision_r1/figures/README.md](revision_r1/figures/README.md).

## Install and reproduce (PowerShell)

Tested on CPython 3.13.8, Windows x64. Use Python 3.13 for the pinned environment. Start in the repository root; no virtual-environment activation is necessary.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B reproduce.py --out run-output-1
.\.venv\Scripts\python.exe -B revision_r1\verify_r1_release.py --out run-r1-check
```

Choose a fresh output directory on each run. `reproduce.py` rebuilds both feature matrices from bundled aggregate panels, runs the five native CatBoost models, verifies predictions against the frozen label-blind checkpoint, replays the unlabeled EM sensitivity, recomputes target RPS (`0.1709543344885125`), Top-10/20/40 hits (`9/16/27`), and review size for 50% recall (`35`), and runs `src/evidence_export/run_checks.py`. `revision_r1/verify_r1_release.py` verifies all 265 R1 file SHA-256 digests, checks published R1 estimates, and renders Supplementary Figures S2 and S3.

## Full model training (optional)

For training from scratch, install `requirements-full.lock` (includes XGBoost, LightGBM, EBM, TabPFN, and PyTorch; TabPFN weights are not redistributed here). Run training in a separate working copy so archived outputs remain untouched:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-full.lock
.\.venv\Scripts\python.exe src/modeling/run_model_benchmark.py screen
.\.venv\Scripts\python.exe src/modeling/run_model_benchmark.py evaluate
.\.venv\Scripts\python.exe src/benchmark_101/run_101_pipeline_benchmark.py
.\.venv\Scripts\python.exe src/benchmark_101/analyze_101_pipeline_results.py
```

## Model roles and prevalence-shift sensitivity

- `models/source_model_1..5.cbm`: Native exports of the locked primary five-seed source-only CatBoost ensemble (`data/modeling_outputs/source_selected_model.joblib` is the equivalent scikit-learn/joblib artifact).
- `data/modeling_outputs/source_reduced_selected_model.joblib`: Separate reduced-feature sensitivity model.
- `data/modeling_outputs/final_application_model_1076.joblib`: Post-evaluation refit on all 1,076 drugs; MUST NOT be used to reproduce the locked 264-drug evaluation.
- Unlabeled EM prevalence-shift adjustment uses temperature-scaled target predictions plus the source prior (shrinkage 50; estimated target prior `0.4676258936 / 0.2479667215 / 0.2844073849`) without accessing target labels.

## External raw inputs and license

Bundled aggregate panels allow all 196 features and all primary/R1 verification checks to run offline. Raw report-level FAERS SQLite databases and quarterly archives are not bundled; see [docs/raw_inputs.md](docs/raw_inputs.md) for external prerequisites.

Original code in this repository is open source under the [MIT License](LICENSE). Third-party public or restricted raw data and software remain subject to their providers' terms; see [LICENSE_STATUS.md](LICENSE_STATUS.md).
