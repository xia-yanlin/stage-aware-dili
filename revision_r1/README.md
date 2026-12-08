# Reproducing the peer-review revision

The model was developed on 812 drugs and evaluated on a separate target cohort of 264 drugs. Drug identifiers join results across analyses. State 2 combines Less and Most DILI concern. Conditional discrimination compares States 2 and 1 among drugs with concern. Top-K hits count State-2 drugs among the first K reviewed.

## Offline release check

From the repository root, use the Python 3.13 environment in the top-level README. The core lock covers verification and figure generation. The full and raw requirements cover additional analysis dependencies. Use fresh output directories.

```powershell
.\.venv\Scripts\python.exe reproduce.py --out run-output-1
.\.venv\Scripts\python.exe revision_r1\verify_r1_release.py --out run-r1-check
```

The checker verifies full-file SHA-256 digests, tests estimates at the published decimal precision, recomputes Murphy identities and permutation exceedances, and renders Figures S2 and S3. A successful run prints `all_pass=true` and writes `verification.json` and `figures/` under the selected output directory. Verification and plotting use only bundled data.

## Manuscript crosswalk

Each directory in `analyses/` contains code in `scripts/` and estimates in `results/`. Table numbers follow the revised manuscript and supplementary workbook.

| Directory | Manuscript location | Results |
|---|---|---|
| 01_comparators | Table 3, Table S9, Fig. 2 | Minimal two-stage and vigiRank-style comparators; target and development OOF metrics. `paired_differences.csv` records the 34-test Holm family. All target intervals use 200,000 draws (seed 20261207). Adjusted p-values are 0.0668 for legacy RPS, 0.0483 for legacy K0.5 and 0.0478 for supervised vigiRank conditional AUROC. |
| 02_endpoint_sensitivity | Table S10 | Less vs Most, DILIrank 1.0/2.0 crosswalk, four-class and order-free metrics, review composition. |
| 03_ablation_circularity | Table S11, Figs. 4 and 7 | F0–F5 feature sets, ablation metrics and paired differences; early-cutoff sensitivity. |
| 04_lowcount_mapping | Table 2, Tables S6 and S12, Fig. 1 | Cohort eligibility, 1–19 cases, report-volume strata and combination exclusions. The eligibility subdirectory gives strict and legacy counts and expanded-target sensitivity. |
| 05_external_calibration | Table 4, Tables S3 and S5, Figs. 5, 8 and S1 | LiverTox, Canada, Japan and Australia estimates and paired intervals. Unlabeled EM and local-label recalibration include 500 split-level metric draws per budget. |
| 06_prevalence_age | Table S13 | Prevalence resampling, enrichment, approval-era strata and market-age models in `age/`. |
| 07_explanation_selection | Table S14, Figs. 3, 4 and 7 | Single-feature and grouped permutations (30 repeats), reduced models, case explanations and selection regret (2,000 bootstrap samples). |
| 08_rps_calibration_burst | Table S15, Fig. S2 | Twelve models under four prior treatments; ten-bin Murphy decomposition with within-bin correction; dynamic SHAP in burst-reporting drugs. |
| 09_serious_nonserious_subsets | Table S16, Fig. S3A–B | Subset-specific retraining and evaluation on 236 drugs with at least 20 serious and 20 non-serious cases (47 State-2). `severity/` gives outcome-fraction correlations for all 264. |
| 10_therapeutic_class_permutations | Table S17, Fig. S3C–D | LiverTox and FAERS SOC assignments, adjusted regressions and 5,000 within-class permutations per system and scope. `permutation_draws.csv` contains individual draws. |

Table 2 gives cohort and data-source denominators. Table 3 gives accuracy and review yield; the top-level replay reproduces the locked ranking. Table 4 gives external evaluation against the four benchmarks. The [figure guide](figures/README.md) identifies every main and supplementary figure.

## Recalculate analyses

Run fitting and table generation in a separate working copy. Scientific scripts write their result, model and cache files there. The verifier checks the archived copies. Both examples use bundled derived inputs:

```
.\.venv\Scripts\python.exe -B revision_r1\analyses\08_rps_calibration_burst\scripts\run_rps_decomp_and_burst.py
.\.venv\Scripts\python.exe -B revision_r1\analyses\10_therapeutic_class_permutations\scripts\run_wp12e.py --regression
```

For comparators, run `01_comparators/scripts/run_comparators.py`. Endpoint analyses use `analyze.py` and `four_fit.py` with the archived label audit. For ablations, run `fit_ablations.py` before `evaluate_ablations.py`. The fitting script resumes from saved predictions. For external intervals and label-budget simulations, run `05_external_calibration/scripts/run_wp5.py`. The market-age model in `06_prevalence_age/scripts/age/run_wp6b.py` uses the archived identity mapping. Explanation and selection analyses use `permutation.py`, `models.py`, `metrics.py` and `frozen_analyses.py`.

## External data boundary

Pass `--raw-data-dir PATH` or set `DILI_RAW_DATA_DIR` to the original analysis-project snapshot. Preserve its layout, including `data/raw/`, `data/processed/`, `configs/` and `dynamic_model_v1/faers_2016_2025/`. Full reconstruction depends on cutoff-specific case databases, quarter manifests, FAERS ASCII packages, original identity resources, DILIrank workbooks, Drugs@FDA products, LiverTox and national reference inputs. Obtain restricted sources from their providers. The public release contains drug-level and aggregate results.

Current S16 definitions use CA/DE/DS/HO/LT/OT/RI for serious cases. Non-serious cases have none of these codes. The OT-only sensitivity includes OT without any of the other six codes. On common236, full-report F0, serious and non-serious fits have EM RPS 0.1572, 0.1506 and 0.1620 and Top-40 yields 27, 26 and 25. Across all 264 target drugs, the death-fraction correlation difference is −0.068. The seven-code primary sensitivity has Spearman ρ = 0.999 against the locked target ranking. Analysis 09 includes the sensitivity result and its replay script, `primary_sensitivity.py`.

For example, after setting `DILI_RAW_DATA_DIR` to the external project root:

```
.\.venv\Scripts\python.exe -B revision_r1\analyses\04_lowcount_mapping\scripts\rebuild.py source --raw-data-dir $env:DILI_RAW_DATA_DIR
```

Repeat for `target`. Low-count and eligibility replays supply the SQLite caches used by the severity analyses. Rebuild membership with `04_lowcount_mapping/scripts/eligibility/scan_counts.py` for each cohort. Report-subset reconstruction proceeds through `09_serious_nonserious_subsets/scripts/scan.py`, `build.py` and `evaluate.py`. The optional eligibility manuscript cross-check reads the original `Supplementary_Tables.xlsx` and `Manuscript_EN.tex` from the external root. Class regressions and permutations use archived assignments; rebuilding assignments requires the original class and indication sources.
