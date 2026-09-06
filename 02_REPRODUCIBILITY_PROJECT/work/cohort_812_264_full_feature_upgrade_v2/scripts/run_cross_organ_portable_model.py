#!/usr/bin/env python
"""Test one portable count/rate/visibility model across liver, heart, and kidney."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


WORKSPACE = next(
    path for path in [*Path(__file__).resolve().parents]
    if (path / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
LOCAL = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2/scripts"
if str(LOCAL) not in sys.path:
    sys.path.insert(0, str(LOCAL))

from run_model_benchmark import SEED, ensure_probability, metrics


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
MODEL_RESULTS = PROJECT / "dynamic_model_v1/model_results"
REPEATS = 5
FOLDS = 5
BOOTSTRAPS = 2000


def binary_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    return {
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
    }


def model(kind: str, classes: int, seed: int):
    if kind == "catboost":
        return CatBoostClassifier(
            iterations=350,
            depth=3,
            learning_rate=0.035,
            l2_leaf_reg=10,
            random_seed=seed,
            loss_function="MultiClass" if classes == 3 else "Logloss",
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.3, max_iter=5000, random_state=seed)),
    ])


def repeated_oof(X: np.ndarray, y: np.ndarray, kind: str, classes: int, seed_offset: int):
    summed = np.zeros((len(y), classes), dtype=float)
    counts = np.zeros(len(y), dtype=int)
    for repeat in range(REPEATS):
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (fit_index, test_index) in enumerate(splitter.split(X, y)):
            fitted = model(kind, classes, SEED + seed_offset + repeat * 10 + fold)
            fitted.fit(X[fit_index], y[fit_index])
            probability = fitted.predict_proba(X[test_index])
            if classes == 2:
                probability = np.column_stack([1 - probability[:, 1], probability[:, 1]])
            probability = ensure_probability(probability)
            summed[test_index] += probability
            counts[test_index] += 1
    return summed / counts[:, None]


def paired_bootstrap(y: np.ndarray, cat: np.ndarray, logistic: np.ndarray, classes: int):
    rng = np.random.default_rng(SEED + 1170 + classes)
    groups = [np.flatnonzero(y == state) for state in range(classes)]
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        if classes == 3:
            cat_metric = metrics(y[index], cat[index])
            logistic_metric = metrics(y[index], logistic[index])
            draws["logistic_minus_catboost_rps"].append(
                logistic_metric["ranked_probability_score"] - cat_metric["ranked_probability_score"]
            )
            draws["catboost_minus_logistic_any_auc"].append(cat_metric["any_auc"] - logistic_metric["any_auc"])
            draws["catboost_minus_logistic_definite_auc"].append(
                cat_metric["definite_conditional_auc"] - logistic_metric["definite_conditional_auc"]
            )
        else:
            cat_metric = binary_metrics(y[index], cat[index, 1])
            logistic_metric = binary_metrics(y[index], logistic[index, 1])
            draws["logistic_minus_catboost_brier"].append(logistic_metric["brier_score"] - cat_metric["brier_score"])
            draws["catboost_minus_logistic_auc"].append(cat_metric["roc_auc"] - logistic_metric["roc_auc"])
    return {
        name: {
            "mean": float(np.mean(values)),
            "ci95": [float(value) for value in np.quantile(values, [0.025, 0.975])],
            "probability_positive": float(np.mean(np.asarray(values) > 0)),
        }
        for name, values in draws.items()
    }


def prepare():
    liver = pd.read_parquet(
        OUTPUT / "source_feature_matrix.parquet",
        columns=["analysis_active_moiety_id", "state", "log_observed_dili", "log_total_cases", "raw_dili_log_rate"],
    ).rename(columns={
        "analysis_active_moiety_id": "identity",
        "log_observed_dili": "log_event_count",
        "raw_dili_log_rate": "log_event_rate",
    })
    heart = pd.read_csv(MODEL_RESULTS / "dictrank_historical_cardiac_panel/cardiac_panel.csv").rename(columns={
        "analysis_parent_id": "identity",
        "log_cardiac_rate": "log_event_rate",
    })
    heart["log_event_count"] = np.log1p(heart["cardiac_cases"].astype(float))
    kidney = pd.read_csv(MODEL_RESULTS / "diril_historical_renal_panel/renal_panel.csv").rename(columns={
        "analysis_parent_id": "identity",
        "log_renal_rate": "log_event_rate",
    })
    kidney["state"] = kidney["label_positive"].astype(int)
    kidney["log_event_count"] = np.log1p(kidney["renal_cases"].astype(float))
    kidney = kidney.loc[kidney["total_cases"].ge(20)].reset_index(drop=True)
    return {
        "liver": (liver, 3),
        "cardiac": (heart, 3),
        "renal": (kidney, 2),
    }


def main() -> int:
    result = {
        "analysis_id": "portable_count_rate_visibility_cross_organ_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "portable_features": ["log_event_count", "log_total_cases", "log_event_rate"],
        "validation": "five repeats of five-fold stratified out-of-fold prediction",
        "organs": {},
    }
    prediction_frames = []
    for organ_index, (organ, (frame, classes)) in enumerate(prepare().items()):
        y = frame["state"].to_numpy(int)
        full_columns = ["log_event_count", "log_total_cases", "log_event_rate"]
        rate_columns = ["log_event_rate"]
        probability = {
            "rate_logistic": repeated_oof(frame[rate_columns].to_numpy(float), y, "logistic", classes, organ_index * 10000),
            "full_logistic": repeated_oof(frame[full_columns].to_numpy(float), y, "logistic", classes, organ_index * 10000 + 1000),
            "portable_catboost": repeated_oof(frame[full_columns].to_numpy(float), y, "catboost", classes, organ_index * 10000 + 2000),
        }
        if classes == 3:
            model_metrics = {name: metrics(y, values) for name, values in probability.items()}
        else:
            model_metrics = {name: binary_metrics(y, values[:, 1]) for name, values in probability.items()}
        result["organs"][organ] = {
            "n": len(frame),
            "classes": classes,
            "state_counts": {str(key): int(value) for key, value in pd.Series(y).value_counts().sort_index().items()},
            "metrics": model_metrics,
            "catboost_vs_full_logistic": paired_bootstrap(
                y, probability["portable_catboost"], probability["full_logistic"], classes
            ),
        }
        for name, values in probability.items():
            block = pd.DataFrame({"identity": frame["identity"], "state": y, "organ": organ, "model": name})
            for state in range(classes):
                block[f"probability_state_{state}"] = values[:, state]
            prediction_frames.append(block)
        print(f"{organ}: {json.dumps(model_metrics, ensure_ascii=False)}", flush=True)
    result["portable_conclusion_rule"] = (
        "The general value of adding event count and total reporting visibility is portable if full logistic "
        "improves on rate-only in all organs. Algorithm superiority is portable only if CatBoost improves "
        "proper scores over full logistic in all organs."
    )
    full_better_all = True
    cat_better_all = True
    for organ, values in result["organs"].items():
        if values["classes"] == 3:
            full_better_all &= values["metrics"]["full_logistic"]["ranked_probability_score"] < values["metrics"]["rate_logistic"]["ranked_probability_score"]
            cat_better_all &= values["metrics"]["portable_catboost"]["ranked_probability_score"] < values["metrics"]["full_logistic"]["ranked_probability_score"]
        else:
            full_better_all &= values["metrics"]["full_logistic"]["brier_score"] < values["metrics"]["rate_logistic"]["brier_score"]
            cat_better_all &= values["metrics"]["portable_catboost"]["brier_score"] < values["metrics"]["full_logistic"]["brier_score"]
    result["portable_feature_principle_supported_all_organs"] = bool(full_better_all)
    result["catboost_superiority_supported_all_organs"] = bool(cat_better_all)
    result["boundary"] = (
        "Cross-organ analyses use organ-specific event definitions and endpoints. They test transport of a "
        "feature principle and model family, not a universal biological risk scale."
    )
    (OUTPUT / "cross_organ_portable_predictions.parquet").write_bytes(
        pd.concat(prediction_frames, ignore_index=True).to_parquet(index=False)
    )
    atomic_path = OUTPUT / "cross_organ_portable_report.json"
    temporary = atomic_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(atomic_path)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
