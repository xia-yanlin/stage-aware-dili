# Reproducibility companion for the DILI concern manuscript

This package reproduces manuscript values from frozen predictions and exports the drug-level evidence used for concern assessment and review prioritization.

## Run the checks and export evidence

Use CPython 3.13 (tested with 3.13.8 on Windows x64). From this extracted directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe run_checks.py --out reproduced_results
```

On Unix, use `python3.13 -m venv .venv`, then `.venv/bin/python` for both installation and the checking command. The lock records the tested Windows environment; other platforms have not been tested. Output must be a new directory. Running again with an existing output directory is rejected to preserve the prior run.

The entry point resolves every input from its own directory, recomputes main metrics and the three later-upgrade candidates, verifies the label-blind checkpoint, and writes a verification report. It regenerates all 264 drug evidence rows and the complete 24-drug Top-40 exchange. It also checks the report-feature/TreeSHAP bridge for all eight exchanged established-concern drugs. No fitting occurs in this command.

Expected target results: full-model RPS 0.1709543345; Top-10/20/40 established-concern hits 9/16/27; 35 reviews for 50% recall. Case-count hits are 6/13/25 and 37 reviews. IC025 hits are 3/7/12 and 82 reviews. Probability metrics use fitted comparator probabilities; count and IC025 queue metrics use their direct scores.

## Contents and roles

- `run_checks.py`: supported portable checking/export entry point.
- `work/cohort_812_264_full_feature_upgrade_v2/outputs`: frozen derived drug matrices, predictions, 196-feature definition, and saved target TreeSHAP. The evaluation model was fitted on 812 source drugs; these 264 target drugs were excluded from model development. This companion does not contain or substitute the later 1,076-drug application model.
- `work/narrative_resource_exploration_20260905/preview`: frozen evidence exports used as numerical references by the root checking entry point.
- `work/knowledge_upgrade_content_20260905`: protocol, experiment script, all three candidates, fixed OOF predictions, rankings, and intervals. Use `run_checks.py` to reproduce these results.
- `figure7_source`: data for manuscript Figure 7 panels A--E and the eight-drug case-analysis tables supporting Supplementary Table S8B.
- `tables`: exact S4B and S8B additions.

To refit the post hoc experiment, copy `run_experiment.py` and `PROTOCOL.md` into a NEW sibling folder under `work`, install optional dependencies and execute the copied script. Preserve the original `results` directory: the experiment rejects overwrite. The source matrices remain in their existing sibling folder. This refit was not repeated during manuscript integration.

## Scope

This companion contains derived drug-level inputs, frozen predictions, metric-checking code, evidence exports, and the post hoc later-upgrade experiment. The parent repository contains the full model-development code; see its README for training and raw-data requirements. Third-party raw sources and restricted vocabularies remain with their providers.

The full-content later-upgrade experiment is an outcome-exposed post hoc extension: 430 drugs, 46 upgrades, 2015Q4 report cutoff, fixed 5-by-5 CV. It showed no clear overall increment over count logistic regression. Its paired intervals condition on saved mean OOF predictions, not refitting uncertainty. SHAP describes model behavior on the State-2 raw-score scale, not causal toxicity or a probability change.

## Reading the data

CSV files can be opened in spreadsheet software; JSON and Markdown files can be read in a text editor. Parquet tables are read by pandas with the pyarrow engine installed through requirements.lock. The run_checks.py command reads these inputs automatically and exports the main drug-level results as CSV.
