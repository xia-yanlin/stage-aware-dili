#!/usr/bin/env python
"""Confirm the source-selected reduced CatBoost and evaluate it once on 264 drugs.

The ``screen`` command uses source labels and target features only.  The
``evaluate`` command is deliberately separate and is the first point at which
target labels are read.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


WORKSPACE = next(
    path for path in [*Path(__file__).resolve().parents]
    if (path / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
LOCAL = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2/scripts"
if str(LOCAL) not in sys.path:
    sys.path.insert(0, str(LOCAL))

from run_model_benchmark import (
    BOOTSTRAPS,
    SEED,
    Candidate,
    apply_temperature,
    atomic_json,
    atomic_parquet,
    ensure_probability,
    fit_model,
    fit_temperature,
    label_shift_em,
    metrics,
    paired_source_bootstrap,
    ranking_utility,
    target_intercept_crossfit,
)


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
SOURCE = OUTPUT / "source_feature_matrix.parquet"
TARGET = OUTPUT / "target_feature_matrix.parquet"
MANIFEST = OUTPUT / "feature_matrix_manifest.json"
ABLATION_OOF = OUTPUT / "source_catboost_block_ablation_oof.parquet"
OLD_TARGET = OUTPUT / "target_evaluated_predictions.parquet"
MODEL_NAME = "catboost_d5_full_no_dynamic"


def columns() -> list[str]:
    blocks = json.loads(MANIFEST.read_text(encoding="utf-8"))["blocks"]
    return sorted(set(sum((blocks[name] for name in ("core", "pv", "context", "phenotype")), [])))


def screen() -> None:
    feature_columns = columns()
    source = pd.read_parquet(SOURCE, columns=["analysis_active_moiety_id", "state", *feature_columns])
    oof = pd.read_parquet(ABLATION_OOF)
    oof = oof.loc[oof["feature_set"].eq("full_no_dynamic")].sort_values("analysis_active_moiety_id")
    source_sorted = source.sort_values("analysis_active_moiety_id")
    if not np.array_equal(oof["analysis_active_moiety_id"].to_numpy(), source_sorted["analysis_active_moiety_id"].to_numpy()):
        raise RuntimeError("Reduced-model OOF identities do not match source identities")
    y = oof["state"].to_numpy(int)
    probability = oof[[f"probability_state_{state}" for state in range(3)]].to_numpy(float)
    temperature = fit_temperature(y, probability)
    source_prior = np.bincount(y, minlength=3).astype(float) / len(y)

    existing = pd.read_parquet(OUTPUT / "source_repeated_oof_predictions.parquet")
    comparisons = {}
    for comparator_name in ("catboost_full_d5", "ebm_full", "multinomial_core", "legacy_rate_then_count", "univariate_count_multinomial"):
        comparator = existing.loc[existing["model"].eq(comparator_name)].sort_values("analysis_active_moiety_id")
        comparator_probability = comparator[[f"probability_state_{state}" for state in range(3)]].to_numpy(float)
        comparisons[comparator_name] = paired_source_bootstrap(y, probability, comparator_probability, BOOTSTRAPS)

    target = pd.read_parquet(TARGET, columns=["analysis_active_moiety_id", *feature_columns])
    candidate = Candidate(MODEL_NAME, "catboost", "full_no_dynamic", 5)
    X_source = source[feature_columns].to_numpy(float)
    X_target = target[feature_columns].to_numpy(float)
    models = []
    predictions = []
    for offset in range(5):
        model = fit_model(candidate, feature_columns, X_source, source["state"].to_numpy(int), SEED + 61000 + offset)
        models.append(model)
        predictions.append(ensure_probability(model.predict_proba(X_target)))
    raw = ensure_probability(np.mean(predictions, axis=0))
    tempered = apply_temperature(raw, temperature)
    shifted, shift_report = label_shift_em(tempered, source_prior)
    frame = pd.DataFrame({"analysis_active_moiety_id": target["analysis_active_moiety_id"]})
    for label, values in (("raw", raw), ("temperature", tempered), ("label_shift", shifted)):
        for state in range(3):
            frame[f"{label}_probability_state_{state}"] = values[:, state]
    atomic_parquet(frame, OUTPUT / "target_reduced_label_blind_predictions.parquet")
    joblib.dump(
        {
            "model_name": MODEL_NAME,
            "candidate": candidate,
            "feature_columns": feature_columns,
            "models": models,
            "temperature": temperature,
            "source_prior": source_prior,
            "label_shift": shift_report,
        },
        OUTPUT / "source_reduced_selected_model.joblib",
        compress=3,
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_origin": "best of prespecified source-only CatBoost feature-block ablations",
        "model": MODEL_NAME,
        "feature_count": len(feature_columns),
        "excluded_block": "dynamic",
        "source_oof_raw": metrics(y, probability),
        "source_oof_temperature": metrics(y, apply_temperature(probability, temperature)),
        "temperature": temperature,
        "paired_source_bootstrap": comparisons,
        "label_shift": shift_report,
        "target_rows_scored_without_labels": len(target),
        "target_labels_read": False,
        "single_target_evaluation_allowed": True,
    }
    atomic_json(report, OUTPUT / "source_reduced_model_confirmation.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def stratified_bootstrap(
    y: np.ndarray,
    reduced: np.ndarray,
    full: np.ndarray,
    count: np.ndarray,
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 770)
    groups = [np.flatnonzero(y == state) for state in range(3)]
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        reduced_metrics = metrics(y[index], reduced[index])
        full_metrics = metrics(y[index], full[index])
        draws["full_minus_reduced_rps"].append(
            full_metrics["ranked_probability_score"] - reduced_metrics["ranked_probability_score"]
        )
        draws["reduced_minus_full_any_auc"].append(reduced_metrics["any_auc"] - full_metrics["any_auc"])
        draws["reduced_minus_full_definite_auc"].append(
            reduced_metrics["definite_conditional_auc"] - full_metrics["definite_conditional_auc"]
        )
        any_y = (y[index] >= 1).astype(int)
        concerned = y[index] >= 1
        definite_y = (y[index][concerned] == 2).astype(int)
        draws["reduced_minus_count_any_auc"].append(
            roc_auc_score(any_y, reduced[index, 1:].sum(axis=1))
            - roc_auc_score(any_y, count[index])
        )
        draws["reduced_minus_count_definite_auc"].append(
            roc_auc_score(definite_y, reduced[index][concerned, 2] / reduced[index][concerned, 1:].sum(axis=1))
            - roc_auc_score(definite_y, count[index][concerned])
        )
    return {
        name: {
            "mean": float(np.mean(values)),
            "ci95": [float(value) for value in np.quantile(values, [0.025, 0.975])],
            "probability_positive": float(np.mean(np.asarray(values) > 0)),
        }
        for name, values in draws.items()
    }


def evaluate() -> None:
    checkpoint = json.loads((OUTPUT / "source_reduced_model_confirmation.json").read_text(encoding="utf-8"))
    if checkpoint.get("target_labels_read") is not False:
        raise RuntimeError("A valid label-blind reduced-model checkpoint is required")
    prediction = pd.read_parquet(OUTPUT / "target_reduced_label_blind_predictions.parquet")
    target = pd.read_parquet(
        TARGET,
        columns=[
            "analysis_active_moiety_id", "state", "log_observed_dili", "raw_dili_log_rate",
            "log_ror_haldane", "log_prr_haldane", "ic025",
        ],
    )
    frame = target.merge(prediction, on="analysis_active_moiety_id", validate="one_to_one")
    y = frame["state"].to_numpy(int)
    probability = {
        label: frame[[f"{label}_probability_state_{state}" for state in range(3)]].to_numpy(float)
        for label in ("raw", "temperature", "label_shift")
    }
    crossfit = target_intercept_crossfit(y, probability["raw"])
    for state in range(3):
        frame[f"target_crossfit_probability_state_{state}"] = crossfit[:, state]
    full_frame = pd.read_parquet(OLD_TARGET).sort_values("analysis_active_moiety_id")
    frame = frame.sort_values("analysis_active_moiety_id").reset_index(drop=True)
    if not np.array_equal(frame["analysis_active_moiety_id"].to_numpy(), full_frame["analysis_active_moiety_id"].to_numpy()):
        raise RuntimeError("Full and reduced target identities differ")
    full_probability = full_frame[[f"raw_probability_state_{state}" for state in range(3)]].to_numpy(float)
    count = frame["log_observed_dili"].to_numpy(float)
    for state in range(3):
        frame[f"full_model_raw_probability_state_{state}"] = full_probability[:, state]
    score_columns = {
        "reduced_model_raw": "raw_probability_state_2",
        "reduced_model_label_shift": "label_shift_probability_state_2",
        "full_model_raw": "full_model_raw_probability_state_2",
        "dili_count": "log_observed_dili",
        "dili_rate": "raw_dili_log_rate",
        "ror": "log_ror_haldane",
        "prr": "log_prr_haldane",
        "ic025": "ic025",
    }
    utility, recall = ranking_utility(frame, score_columns)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_selected_source_only": MODEL_NAME,
        "target_n": len(frame),
        "state_counts": {str(k): int(v) for k, v in frame["state"].value_counts().sort_index().items()},
        "metrics": {
            **{label: metrics(y, values) for label, values in probability.items()},
            "target_crossfit_intercept_secondary": metrics(y, crossfit),
            "previous_full_catboost_raw": metrics(y, full_probability),
        },
        "predicted_class_proportions": {label: values.mean(axis=0).tolist() for label, values in probability.items()},
        "observed_class_proportions": (np.bincount(y, minlength=3) / len(y)).tolist(),
        "paired_state_stratified_bootstrap": stratified_bootstrap(y, probability["raw"], full_probability, count),
        "ranking_50pct_recall": recall,
        "target_crossfit_intercept_is_secondary_not_deployable": True,
        "target_was_evaluated_once_after_source_only_feature_block_selection": True,
    }
    atomic_parquet(frame, OUTPUT / "target_reduced_evaluated_predictions.parquet")
    utility.to_csv(OUTPUT / "target_reduced_ranking_utility.csv", index=False, encoding="utf-8-sig")
    atomic_json(result, OUTPUT / "target_reduced_evaluation_report.json")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("screen", "evaluate"))
    args = parser.parse_args()
    if args.mode == "screen":
        screen()
    else:
        evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
