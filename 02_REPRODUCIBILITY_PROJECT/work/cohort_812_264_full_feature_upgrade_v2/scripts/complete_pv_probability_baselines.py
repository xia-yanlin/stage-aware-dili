#!/usr/bin/env python
"""Complete fair univariate probability baselines for standard PV statistics."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
FEATURES = [
    "raw_dili_log_rate",
    "log_observed_dili",
    "log_ror_haldane",
    "log_ror_lower95",
    "log_prr_haldane",
    "ic_expected",
    "ic025",
    "log_observed_expected_shrunk",
]
REPEATS = 5
FOLDS = 5
BOOTSTRAPS = 2000


def fitted(seed: int):
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.3, max_iter=5000, random_state=seed)),
    ])


def bootstrap(y: np.ndarray, primary: np.ndarray, baseline: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED + 1710)
    groups = [np.flatnonzero(y == state) for state in range(3)]
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        primary_metric = metrics(y[index], primary[index])
        baseline_metric = metrics(y[index], baseline[index])
        draws["baseline_minus_primary_rps"].append(
            baseline_metric["ranked_probability_score"] - primary_metric["ranked_probability_score"]
        )
        draws["primary_minus_baseline_any_auc"].append(primary_metric["any_auc"] - baseline_metric["any_auc"])
        draws["primary_minus_baseline_definite_auc"].append(
            primary_metric["definite_conditional_auc"] - baseline_metric["definite_conditional_auc"]
        )
    return {
        name: {
            "mean": float(np.mean(values)),
            "ci95": [float(value) for value in np.quantile(values, [0.025, 0.975])],
            "probability_positive": float(np.mean(np.asarray(values) > 0)),
        }
        for name, values in draws.items()
    }


def main() -> int:
    source = pd.read_parquet(
        OUTPUT / "source_feature_matrix.parquet",
        columns=["analysis_active_moiety_id", "state", *FEATURES],
    )
    target = pd.read_parquet(
        OUTPUT / "target_feature_matrix.parquet",
        columns=["analysis_active_moiety_id", "state", *FEATURES],
    )
    source_y = source["state"].to_numpy(int)
    target_y = target["state"].to_numpy(int)
    source_rows = []
    target_rows = []
    prediction_frames = []
    for feature_index, feature in enumerate(FEATURES):
        X = source[[feature]].to_numpy(float)
        summed = np.zeros((len(source), 3), dtype=float)
        counts = np.zeros(len(source), dtype=int)
        for repeat in range(REPEATS):
            splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
            for fold, (fit_index, test_index) in enumerate(splitter.split(X, source_y)):
                model = fitted(SEED + feature_index * 1000 + repeat * 10 + fold)
                model.fit(X[fit_index], source_y[fit_index])
                summed[test_index] += ensure_probability(model.predict_proba(X[test_index]))
                counts[test_index] += 1
        source_probability = summed / counts[:, None]
        source_rows.append({"feature": feature, **metrics(source_y, source_probability)})
        final = fitted(SEED + 1800 + feature_index)
        final.fit(X, source_y)
        target_probability = ensure_probability(final.predict_proba(target[[feature]].to_numpy(float)))
        target_rows.append({"feature": feature, **metrics(target_y, target_probability)})
        block = pd.DataFrame({
            "analysis_active_moiety_id": target["analysis_active_moiety_id"],
            "state": target_y,
            "feature": feature,
        })
        for state in range(3):
            block[f"probability_state_{state}"] = target_probability[:, state]
        prediction_frames.append(block)
        print(feature, source_rows[-1]["ranked_probability_score"], target_rows[-1]["ranked_probability_score"], flush=True)
    source_ranking = pd.DataFrame(source_rows).sort_values("ranked_probability_score").reset_index(drop=True)
    target_result = pd.DataFrame(target_rows).sort_values("ranked_probability_score").reset_index(drop=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    primary_frame = pd.read_parquet(OUTPUT / "target_evaluated_predictions.parquet").sort_values("analysis_active_moiety_id")
    primary = primary_frame[[f"raw_probability_state_{state}" for state in range(3)]].to_numpy(float)
    best_source_feature = str(source_ranking.iloc[0]["feature"])
    best = predictions.loc[predictions["feature"].eq(best_source_feature)].sort_values("analysis_active_moiety_id")
    best_probability = best[[f"probability_state_{state}" for state in range(3)]].to_numpy(float)
    report = {
        "analysis_id": "complete_univariate_pv_probability_baselines",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "best univariate PV probability baseline selected by source repeated OOF RPS",
        "source_selected_baseline": best_source_feature,
        "source_metrics": source_ranking.to_dict(orient="records"),
        "target_metrics_reported_without_reselection": target_result.to_dict(orient="records"),
        "target_primary_vs_source_selected_baseline": bootstrap(target_y, primary, best_probability),
        "boundary": "A target-only AUC maximum is descriptive and is not used to reselect the baseline.",
    }
    source_ranking.to_csv(OUTPUT / "pv_univariate_source_ranking.csv", index=False, encoding="utf-8-sig")
    target_result.to_csv(OUTPUT / "pv_univariate_target_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_parquet(OUTPUT / "pv_univariate_target_predictions.parquet", index=False)
    temporary = OUTPUT / "pv_univariate_probability_report.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUTPUT / "pv_univariate_probability_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
