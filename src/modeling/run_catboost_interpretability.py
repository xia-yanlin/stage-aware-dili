#!/usr/bin/env python
"""TreeSHAP interpretation for the frozen 812-to-264 CatBoost analysis.

The analysis has four outputs: repeated source out-of-fold explanations,
five-seed frozen target explanations, feature/block summaries, and local
explanations for three prespecified top-ranked target drugs.  It does not
select or refit the primary model on target labels.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/modeling_outputs"
SOURCE_PATH = OUTPUT / "source_feature_matrix.parquet"
TARGET_PATH = OUTPUT / "target_feature_matrix.parquet"
MANIFEST_PATH = OUTPUT / "feature_matrix_manifest.json"
ARTIFACT_PATH = OUTPUT / "source_selected_model.joblib"
PREDICTION_PATH = OUTPUT / "target_label_blind_predictions.parquet"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_model_benchmark as benchmark  # noqa: E402

# The original model artifact was created while run_model_benchmark.py was
# executed as __main__.  Expose the same class names before joblib.load.
Candidate = benchmark.Candidate
LegacyContinuation = benchmark.LegacyContinuation
CatBoostContinuation = benchmark.CatBoostContinuation
StageMixtureLogistic = benchmark.StageMixtureLogistic

SEED = benchmark.SEED
REPEATS = benchmark.REPEATS
FOLDS = benchmark.FOLDS
STATES = benchmark.STATES
PRESPECIFIED_EXEMPLARS = [
    "Fingolimod hydrochloride",
    "Dolutegravir sodium",
    "Liraglutide",
]


def atomic_json(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def ranked_probability_score(y: np.ndarray, probability: np.ndarray) -> float:
    observed = np.eye(STATES)[y]
    return float(np.mean(np.sum((np.cumsum(probability, axis=1)[:, :-1] - np.cumsum(observed, axis=1)[:, :-1]) ** 2, axis=1) / 2.0))


def shap_values(model: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return [row, class, feature] SHAP, expected values, additivity error."""
    raw = np.asarray(model.get_feature_importance(Pool(X), type="ShapValues"), dtype=float)
    feature_count = X.shape[1]
    if raw.ndim != 3:
        raise RuntimeError(f"Unexpected multiclass SHAP shape: {raw.shape}")
    if raw.shape[1] == STATES and raw.shape[2] == feature_count + 1:
        values = raw[:, :, :-1]
        expected = raw[:, :, -1]
    elif raw.shape[2] == STATES and raw.shape[1] == feature_count + 1:
        values = np.transpose(raw[:, :-1, :], (0, 2, 1))
        expected = raw[:, -1, :]
    else:
        raise RuntimeError(f"Cannot orient multiclass SHAP shape: {raw.shape}")
    logits = np.asarray(model.predict(X, prediction_type="RawFormulaVal"), dtype=float)
    reconstructed = expected + values.sum(axis=2)
    additivity_error = float(np.max(np.abs(reconstructed - logits)))
    return values, expected, additivity_error


def pairwise_rank_stability(importance: np.ndarray) -> dict[str, float]:
    correlations: list[float] = []
    top10_overlaps: list[int] = []
    for first in range(len(importance)):
        for second in range(first + 1, len(importance)):
            correlation = spearmanr(importance[first], importance[second]).statistic
            correlations.append(float(correlation))
            first_top = set(np.argsort(-importance[first])[:10])
            second_top = set(np.argsort(-importance[second])[:10])
            top10_overlaps.append(len(first_top & second_top))
    return {
        "pairwise_rank_spearman_min": float(np.min(correlations)),
        "pairwise_rank_spearman_median": float(np.median(correlations)),
        "pairwise_rank_spearman_max": float(np.max(correlations)),
        "pairwise_top10_overlap_min": int(np.min(top10_overlaps)),
        "pairwise_top10_overlap_median": float(np.median(top10_overlaps)),
        "pairwise_top10_overlap_max": int(np.max(top10_overlaps)),
    }


def feature_summary(
    dataset: str,
    X: np.ndarray,
    values: np.ndarray,
    feature_columns: list[str],
    block_by_feature: dict[str, str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    state2_importance = np.mean(np.abs(values[:, 2, :]), axis=0)
    state2_rank = pd.Series(state2_importance).rank(method="min", ascending=False).astype(int).to_numpy()
    for index, feature in enumerate(feature_columns):
        x = X[:, index]
        shap2 = values[:, 2, index]
        finite = np.isfinite(x) & np.isfinite(shap2)
        x_finite = x[finite]
        shap_finite = shap2[finite]
        if len(np.unique(x_finite)) > 1:
            rho = float(spearmanr(x_finite, shap_finite).statistic)
            low_cut, high_cut = np.quantile(x_finite, [0.2, 0.8])
            low = shap_finite[x_finite <= low_cut]
            high = shap_finite[x_finite >= high_cut]
            high_minus_low = float(np.mean(high) - np.mean(low))
            low_mean = float(np.mean(low))
            high_mean = float(np.mean(high))
        else:
            rho = float("nan")
            high_minus_low = 0.0
            low_mean = float(np.mean(shap_finite))
            high_mean = low_mean
        rows.append(
            {
                "dataset": dataset,
                "feature": feature,
                "block": block_by_feature[feature],
                "mean_abs_shap_state_0": float(np.mean(np.abs(values[:, 0, index]))),
                "mean_abs_shap_state_1": float(np.mean(np.abs(values[:, 1, index]))),
                "mean_abs_shap_state_2": float(state2_importance[index]),
                "mean_abs_shap_all_states": float(np.mean(np.abs(values[:, :, index]))),
                "state_2_importance_rank": int(state2_rank[index]),
                "state_2_spearman_feature_vs_shap": rho,
                "state_2_high_quintile_minus_low_quintile_shap": high_minus_low,
                "state_2_low_quintile_mean_shap": low_mean,
                "state_2_high_quintile_mean_shap": high_mean,
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "state_2_importance_rank"])


def block_summary(feature_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, dataset_frame in feature_frame.groupby("dataset", sort=False):
        total = float(dataset_frame["mean_abs_shap_state_2"].sum())
        for block, frame in dataset_frame.groupby("block", sort=False):
            block_sum = float(frame["mean_abs_shap_state_2"].sum())
            rows.append(
                {
                    "dataset": dataset,
                    "block": block,
                    "feature_count": int(len(frame)),
                    "state_2_mean_abs_shap_sum": block_sum,
                    "state_2_mean_abs_shap_share": block_sum / total,
                    "state_2_mean_abs_shap_per_feature": float(frame["mean_abs_shap_state_2"].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(["dataset", "state_2_mean_abs_shap_share"], ascending=[True, False])


def long_shap_frame(
    dataset: str,
    identities: np.ndarray,
    X: np.ndarray,
    values: np.ndarray,
    feature_columns: list[str],
) -> pd.DataFrame:
    row_count, feature_count = X.shape
    return pd.DataFrame(
        {
            "dataset": dataset,
            "analysis_active_moiety_id": np.repeat(identities, feature_count),
            "feature": np.tile(np.asarray(feature_columns, dtype=object), row_count),
            "feature_value": X.reshape(-1),
            "shap_state_0_logit": values[:, 0, :].reshape(-1),
            "shap_state_1_logit": values[:, 1, :].reshape(-1),
            "shap_state_2_logit": values[:, 2, :].reshape(-1),
        }
    )


def local_explanations(
    target: pd.DataFrame,
    target_values: np.ndarray,
    feature_columns: list[str],
    block_by_feature: dict[str, str],
    stored_predictions: pd.DataFrame,
) -> pd.DataFrame:
    probability_by_id = stored_predictions.set_index("analysis_active_moiety_id")["raw_probability_state_2"]
    rows: list[dict[str, Any]] = []
    for requested_name in PRESPECIFIED_EXEMPLARS:
        matches = target["compound_names"].astype(str).str.contains(requested_name, case=False, regex=False)
        if int(matches.sum()) != 1:
            raise RuntimeError(f"Expected one target match for {requested_name}, found {int(matches.sum())}")
        row_index = int(np.flatnonzero(matches.to_numpy())[0])
        identity = str(target.iloc[row_index]["analysis_active_moiety_id"])
        contributions = target_values[row_index, 2, :]
        order = np.argsort(-np.abs(contributions))[:12]
        for rank, feature_index in enumerate(order, start=1):
            contribution = float(contributions[feature_index])
            rows.append(
                {
                    "requested_drug": requested_name,
                    "compound_names": str(target.iloc[row_index]["compound_names"]),
                    "analysis_active_moiety_id": identity,
                    "observed_state": int(target.iloc[row_index]["state"]),
                    "raw_probability_state_2": float(probability_by_id.loc[identity]),
                    "local_absolute_rank": rank,
                    "feature": feature_columns[feature_index],
                    "block": block_by_feature[feature_columns[feature_index]],
                    "feature_value": float(target.iloc[row_index][feature_columns[feature_index]]),
                    "shap_state_2_logit": contribution,
                    "contribution_direction": "toward_state_2" if contribution > 0 else "away_from_state_2",
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    feature_sets = benchmark.feature_sets(manifest["blocks"])
    feature_columns = feature_sets["full"]
    block_by_feature = {
        feature: block
        for block, features in manifest["blocks"].items()
        for feature in features
    }
    source = pd.read_parquet(SOURCE_PATH).sort_values("analysis_active_moiety_id").reset_index(drop=True)
    target = pd.read_parquet(TARGET_PATH).sort_values("analysis_active_moiety_id").reset_index(drop=True)
    X_source = source[feature_columns].to_numpy(float)
    y_source = source["state"].to_numpy(int)
    X_target = target[feature_columns].to_numpy(float)
    candidate = next(item for item in benchmark.CANDIDATES if item.name == "catboost_full_d5")
    candidate_index = benchmark.CANDIDATES.index(candidate)

    source_shap_sum = np.zeros((len(source), STATES, len(feature_columns)), dtype=float)
    source_expected_sum = np.zeros((len(source), STATES), dtype=float)
    source_probability_sum = np.zeros((len(source), STATES), dtype=float)
    source_counts = np.zeros(len(source), dtype=int)
    source_repeat_importance: list[np.ndarray] = []
    source_additivity_errors: list[float] = []

    for repeat in range(REPEATS):
        repeat_values = np.zeros_like(source_shap_sum)
        repeat_seen = np.zeros(len(source), dtype=bool)
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (fit_index, test_index) in enumerate(splitter.split(X_source, y_source)):
            model = benchmark.fit_model(
                candidate,
                feature_columns,
                X_source[fit_index],
                y_source[fit_index],
                SEED + candidate_index * 1000 + repeat * 10 + fold,
            )
            probability = benchmark.ensure_probability(model.predict_proba(X_source[test_index]))
            values, expected, additivity_error = shap_values(model, X_source[test_index])
            source_shap_sum[test_index] += values
            source_expected_sum[test_index] += expected
            source_probability_sum[test_index] += probability
            source_counts[test_index] += 1
            repeat_values[test_index] = values
            repeat_seen[test_index] = True
            source_additivity_errors.append(additivity_error)
            print(f"source SHAP repeat {repeat + 1}/{REPEATS}, fold {fold + 1}/{FOLDS}", flush=True)
        if not repeat_seen.all():
            raise RuntimeError(f"Incomplete source SHAP coverage in repeat {repeat}")
        source_repeat_importance.append(np.mean(np.abs(repeat_values[:, 2, :]), axis=0))

    if not np.all(source_counts == REPEATS):
        raise RuntimeError("Repeated source SHAP coverage failure")
    source_values = source_shap_sum / source_counts[:, None, None]
    source_expected = source_expected_sum / source_counts[:, None]
    source_probability = benchmark.ensure_probability(source_probability_sum / source_counts[:, None])

    # Load and verify the five frozen source-fit models used for target scoring.
    artifact = joblib.load(ARTIFACT_PATH)
    if artifact["winner_name"] != "catboost_full_d5" or artifact["feature_columns"] != feature_columns:
        raise RuntimeError("Frozen artifact does not match the declared full CatBoost winner")
    stored_predictions = pd.read_parquet(PREDICTION_PATH).sort_values("analysis_active_moiety_id").reset_index(drop=True)
    if not np.array_equal(
        stored_predictions["analysis_active_moiety_id"].to_numpy(),
        target["analysis_active_moiety_id"].to_numpy(),
    ):
        raise RuntimeError("Target feature and prediction identities are not aligned")

    target_shap_sum = np.zeros((len(target), STATES, len(feature_columns)), dtype=float)
    target_expected_sum = np.zeros((len(target), STATES), dtype=float)
    target_probability_models: list[np.ndarray] = []
    target_seed_importance: list[np.ndarray] = []
    target_additivity_errors: list[float] = []
    for model_index, model in enumerate(artifact["models"]):
        probability = benchmark.ensure_probability(model.predict_proba(X_target))
        values, expected, additivity_error = shap_values(model, X_target)
        target_shap_sum += values
        target_expected_sum += expected
        target_probability_models.append(probability)
        target_seed_importance.append(np.mean(np.abs(values[:, 2, :]), axis=0))
        target_additivity_errors.append(additivity_error)
        print(f"target frozen SHAP model {model_index + 1}/{len(artifact['models'])}", flush=True)

    target_values = target_shap_sum / len(artifact["models"])
    target_expected = target_expected_sum / len(artifact["models"])
    target_probability = benchmark.ensure_probability(np.mean(target_probability_models, axis=0))
    stored_raw = stored_predictions[[f"raw_probability_state_{state}" for state in range(STATES)]].to_numpy(float)
    target_probability_max_abs_difference = float(np.max(np.abs(target_probability - stored_raw)))

    source_feature_summary = feature_summary(
        "source_repeated_oof", X_source, source_values, feature_columns, block_by_feature
    )
    target_feature_summary = feature_summary(
        "target_frozen_ensemble", X_target, target_values, feature_columns, block_by_feature
    )
    features = pd.concat([source_feature_summary, target_feature_summary], ignore_index=True)
    blocks = block_summary(features)

    stability_rows: list[dict[str, Any]] = []
    for index, importance in enumerate(source_repeat_importance):
        ranks = pd.Series(importance).rank(method="min", ascending=False).astype(int).to_numpy()
        for feature_index, feature in enumerate(feature_columns):
            stability_rows.append(
                {
                    "dataset": "source_repeated_oof",
                    "replicate": index,
                    "feature": feature,
                    "block": block_by_feature[feature],
                    "mean_abs_shap_state_2": float(importance[feature_index]),
                    "state_2_importance_rank": int(ranks[feature_index]),
                }
            )
    for index, importance in enumerate(target_seed_importance):
        ranks = pd.Series(importance).rank(method="min", ascending=False).astype(int).to_numpy()
        for feature_index, feature in enumerate(feature_columns):
            stability_rows.append(
                {
                    "dataset": "target_frozen_ensemble",
                    "replicate": index,
                    "feature": feature,
                    "block": block_by_feature[feature],
                    "mean_abs_shap_state_2": float(importance[feature_index]),
                    "state_2_importance_rank": int(ranks[feature_index]),
                }
            )
    stability = pd.DataFrame(stability_rows)

    local = local_explanations(target, target_values, feature_columns, block_by_feature, stored_predictions)
    source_long = long_shap_frame(
        "source_repeated_oof", source["analysis_active_moiety_id"].to_numpy(), X_source, source_values, feature_columns
    )
    target_long = long_shap_frame(
        "target_frozen_ensemble", target["analysis_active_moiety_id"].to_numpy(), X_target, target_values, feature_columns
    )

    source_importance = np.asarray(source_repeat_importance)
    target_importance = np.asarray(target_seed_importance)
    source_stability = pairwise_rank_stability(source_importance)
    target_stability = pairwise_rank_stability(target_importance)
    source_mean = source_feature_summary.set_index("feature")["mean_abs_shap_state_2"].loc[feature_columns].to_numpy()
    target_mean = target_feature_summary.set_index("feature")["mean_abs_shap_state_2"].loc[feature_columns].to_numpy()
    cross_dataset_rank_spearman = float(spearmanr(source_mean, target_mean).statistic)

    top_target = target_feature_summary.nsmallest(15, "state_2_importance_rank")
    top_source = source_feature_summary.nsmallest(15, "state_2_importance_rank")
    top10_source = set(source_feature_summary.nsmallest(10, "state_2_importance_rank")["feature"])
    top10_target = set(target_feature_summary.nsmallest(10, "state_2_importance_rank")["feature"])

    report = {
        "analysis_id": "cohort_812_264_catboost_interpretability_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "source-selected full CatBoost depth 5",
        "source_rows": int(len(source)),
        "target_rows": int(len(target)),
        "feature_count": int(len(feature_columns)),
        "method": {
            "source": "5 repeats x 5 folds; TreeSHAP calculated only on each held-out fold and averaged per drug",
            "target": "TreeSHAP from each of the five frozen source-fit CatBoost models, averaged per drug",
            "scale": "class-specific CatBoost raw-logit contribution",
            "target_labels_used_to_generate_explanations": False,
        },
        "reproduction": {
            "source_repeated_oof_rps": ranked_probability_score(y_source, source_probability),
            "expected_source_repeated_oof_rps": 0.15573107733790345,
            "target_probability_max_abs_difference_vs_frozen_file": target_probability_max_abs_difference,
            "source_tree_shap_max_additivity_error": float(np.max(source_additivity_errors)),
            "target_tree_shap_max_additivity_error": float(np.max(target_additivity_errors)),
        },
        "stability": {
            "source_repeats": source_stability,
            "target_frozen_seeds": target_stability,
            "source_vs_target_feature_importance_rank_spearman": cross_dataset_rank_spearman,
            "source_target_top10_overlap": int(len(top10_source & top10_target)),
            "source_target_top10_shared_features": sorted(top10_source & top10_target),
        },
        "top_15_source_state_2": top_source.to_dict(orient="records"),
        "top_15_target_state_2": top_target.to_dict(orient="records"),
        "block_summary": blocks.to_dict(orient="records"),
        "prespecified_exemplars": local.to_dict(orient="records"),
        "interpretation_boundary": (
            "TreeSHAP describes how the fitted model distributes class-specific raw-logit contributions. "
            "It does not identify causal drug toxicity mechanisms, and correlated features can share or substitute importance."
        ),
    }

    atomic_csv(features, OUTPUT / "catboost_shap_global_feature_summary.csv")
    atomic_csv(blocks, OUTPUT / "catboost_shap_block_summary.csv")
    atomic_csv(stability, OUTPUT / "catboost_shap_stability.csv")
    atomic_csv(local, OUTPUT / "catboost_shap_prespecified_drug_explanations.csv")
    atomic_parquet(source_long, OUTPUT / "source_repeated_oof_tree_shap.parquet")
    atomic_parquet(target_long, OUTPUT / "target_frozen_tree_shap.parquet")
    atomic_parquet(
        pd.DataFrame(
            {
                "analysis_active_moiety_id": source["analysis_active_moiety_id"],
                "state": source["state"],
                "probability_state_0": source_probability[:, 0],
                "probability_state_1": source_probability[:, 1],
                "probability_state_2": source_probability[:, 2],
                "expected_logit_state_0": source_expected[:, 0],
                "expected_logit_state_1": source_expected[:, 1],
                "expected_logit_state_2": source_expected[:, 2],
            }
        ),
        OUTPUT / "source_repeated_oof_tree_shap_predictions.parquet",
    )
    atomic_parquet(
        pd.DataFrame(
            {
                "analysis_active_moiety_id": target["analysis_active_moiety_id"],
                "state": target["state"],
                "probability_state_0": target_probability[:, 0],
                "probability_state_1": target_probability[:, 1],
                "probability_state_2": target_probability[:, 2],
                "expected_logit_state_0": target_expected[:, 0],
                "expected_logit_state_1": target_expected[:, 1],
                "expected_logit_state_2": target_expected[:, 2],
            }
        ),
        OUTPUT / "target_frozen_tree_shap_predictions.parquet",
    )
    atomic_json(report, OUTPUT / "catboost_interpretability_report.json")
    print(json.dumps(report["reproduction"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(report["stability"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
