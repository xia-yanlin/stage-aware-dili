#!/usr/bin/env python
"""Recompute LiverTox, Canada, JADER, and Australia analyses for the new model."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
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
    LegacyContinuation,
    atomic_json,
    atomic_parquet,
    ensure_probability,
    metrics,
)


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
OLD = PROJECT / "work/cohort_812_264_model_upgrade_v1/outputs"


def score_metrics(frame: pd.DataFrame, score: str, label: str = "state") -> dict[str, Any]:
    values = frame[score].to_numpy(float)
    state = frame[label].to_numpy(int)
    any_y = (state >= 1).astype(int)
    concerned = state >= 1
    definite_y = (state[concerned] == 2).astype(int)
    return {
        "n": int(len(frame)),
        "state_counts": {str(key): int(value) for key, value in frame[label].value_counts().sort_index().items()},
        "any_concern": {
            "auc": float(roc_auc_score(any_y, values)),
            "average_precision": float(average_precision_score(any_y, values)),
        },
        "definite_given_concern": {
            "auc": float(roc_auc_score(definite_y, values[concerned])),
            "average_precision": float(average_precision_score(definite_y, values[concerned])),
        },
        "spearman_state": float(spearmanr(state, values).statistic),
    }


def probability_columns(prefix: str) -> list[str]:
    return [f"{prefix}_probability_state_{state}" for state in range(3)]


def rank_yield(frame: pd.DataFrame, score: str, label: str = "state") -> dict[str, Any]:
    ordered = frame.sort_values([score, "analysis_active_moiety_id"], ascending=[False, True], kind="mergesort")
    positives = int(frame[label].eq(2).sum())
    result: dict[str, Any] = {}
    for budget in (10, 20, 40):
        selected = ordered.head(min(budget, len(ordered)))
        hits = int(selected[label].eq(2).sum())
        result[f"top_{budget}"] = {
            "reviewed": int(len(selected)),
            "definite_hits": hits,
            "precision": float(hits / len(selected)),
            "recall": float(hits / positives) if positives else float("nan"),
        }
    target_hits = int(np.ceil(positives * 0.5))
    cumulative = ordered[label].eq(2).cumsum().to_numpy()
    if target_hits and np.any(cumulative >= target_hits):
        needed = int(np.flatnonzero(cumulative >= target_hits)[0] + 1)
        result["reviews_for_50pct_recall"] = needed
        result["work_reduction"] = float(1 - needed / len(frame))
    return result


def fusion(frame: pd.DataFrame, first: str, second: str, name: str) -> str:
    column = f"fusion_{name}"
    frame[column] = (
        frame[first].rank(method="average", pct=True, ascending=True)
        + frame[second].rank(method="average", pct=True, ascending=True)
    ) / 2
    return column


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, float)
    return {
        "mean": float(array.mean()),
        "ci95_low": float(np.quantile(array, 0.025)),
        "ci95_high": float(np.quantile(array, 0.975)),
        "probability_positive": float(np.mean(array > 0)),
    }


def liver_bootstrap(frame: pd.DataFrame) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 880)
    state = frame["external_state"].to_numpy(int)
    groups = [np.flatnonzero(state == value) for value in range(3)]
    cat = frame[probability_columns("raw")].to_numpy(float)
    legacy = frame[[f"legacy_probability_state_{value}" for value in range(3)]].to_numpy(float)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        cat_metric = metrics(state[index], cat[index])
        legacy_metric = metrics(state[index], legacy[index])
        subset = frame.iloc[index]
        rate_metric = score_metrics(subset, "raw_dili_log_rate", "external_state")
        count_metric = score_metrics(subset, "log_observed_dili", "external_state")
        draws["legacy_minus_catboost_rps"].append(
            legacy_metric["ranked_probability_score"] - cat_metric["ranked_probability_score"]
        )
        draws["catboost_minus_legacy_any_auc"].append(cat_metric["any_auc"] - legacy_metric["any_auc"])
        draws["catboost_minus_legacy_definite_auc"].append(
            cat_metric["definite_conditional_auc"] - legacy_metric["definite_conditional_auc"]
        )
        draws["rate_minus_count_any_auc"].append(
            rate_metric["any_concern"]["auc"] - count_metric["any_concern"]["auc"]
        )
        draws["count_minus_rate_definite_auc"].append(
            count_metric["definite_given_concern"]["auc"] - rate_metric["definite_given_concern"]["auc"]
        )
    return {name: summarize(values) for name, values in draws.items()}


def main() -> int:
    target = pd.read_parquet(OUTPUT / "target_feature_matrix.parquet")
    predictions = pd.read_parquet(OUTPUT / "target_evaluated_predictions.parquet")
    reduced = pd.read_parquet(OUTPUT / "target_reduced_evaluated_predictions.parquet")[
        ["analysis_active_moiety_id", *[f"raw_probability_state_{state}" for state in range(3)]]
    ].rename(columns={f"raw_probability_state_{state}": f"reduced_probability_state_{state}" for state in range(3)})
    identity_columns = [
        "analysis_active_moiety_id", "compound_names", "state", "label_v2", "ltkb_ids",
        "parent_structure_id", "registry_drug_ids", "raw_dili_log_rate", "log_observed_dili",
        "log_total_cases", "log_ror_haldane", "log_prr_haldane", "ic025",
    ]
    frame = target[identity_columns].merge(
        predictions[["analysis_active_moiety_id", *probability_columns("raw"), *probability_columns("label_shift")]],
        on="analysis_active_moiety_id", validate="one_to_one",
    ).merge(reduced, on="analysis_active_moiety_id", validate="one_to_one")
    frame["model_expected_state"] = frame["raw_probability_state_1"] + 2 * frame["raw_probability_state_2"]

    source = pd.read_parquet(
        OUTPUT / "source_feature_matrix.parquet",
        columns=["state", "raw_dili_log_rate", "log_observed_dili", "log_total_cases"],
    )
    legacy_columns = ["raw_dili_log_rate", "log_observed_dili", "log_total_cases"]
    legacy = LegacyContinuation(0, 1, SEED + 881).fit(
        source[legacy_columns].to_numpy(float), source["state"].to_numpy(int)
    )
    legacy_probability = ensure_probability(legacy.predict_proba(frame[legacy_columns].to_numpy(float)))
    for state in range(3):
        frame[f"legacy_probability_state_{state}"] = legacy_probability[:, state]

    old_liver = pd.read_csv(OLD / "external_264/livertox_264_drug_level.csv", usecols=[
        "analysis_active_moiety_id", "livertox_grade", "external_state"
    ])
    liver = frame.merge(old_liver, on="analysis_active_moiety_id", validate="one_to_one")
    liver_state = liver["external_state"].to_numpy(int)
    liver_models = {
        "full_catboost_raw": metrics(liver_state, liver[probability_columns("raw")].to_numpy(float)),
        "full_catboost_label_shift": metrics(liver_state, liver[probability_columns("label_shift")].to_numpy(float)),
        "reduced_catboost_raw": metrics(
            liver_state, liver[[f"reduced_probability_state_{state}" for state in range(3)]].to_numpy(float)
        ),
        "legacy_rate_then_count": metrics(
            liver_state, liver[[f"legacy_probability_state_{state}" for state in range(3)]].to_numpy(float)
        ),
    }
    liver_scores = {
        score: score_metrics(liver, score, "external_state")
        for score in ("raw_dili_log_rate", "log_observed_dili", "log_total_cases", "log_ror_haldane", "ic025")
    }

    canada_data = pd.read_csv(OLD / "canada_264/drug_level_results.csv").drop(
        columns=["compound_names", "label_v2", "state"], errors="ignore"
    )
    canada = frame.merge(canada_data, on="analysis_active_moiety_id", validate="one_to_one")
    canada_model_fusion = fusion(canada, "raw_probability_state_2", "suspect_hepatic_count", "model_canada_count")
    canada_count_visibility = fusion(canada, "log_observed_dili", "suspect_total_report_count", "faers_count_canada_visibility")
    canada_scores = [
        "raw_probability_state_2", "suspect_hepatic_count", "suspect_hepatic_proportion",
        "suspect_total_report_count", canada_model_fusion, canada_count_visibility,
    ]

    old_australia = pd.read_csv(OLD / "external_264/australia_264_drug_level.csv", usecols=[
        "analysis_active_moiety_id", "australia_suspect_hepatobiliary_cases", "australia_name_mapped"
    ])
    australia = frame.merge(old_australia, on="analysis_active_moiety_id", validate="one_to_one")
    australia = australia.loc[australia["australia_name_mapped"].eq(True)].copy()
    australia_fusion = fusion(
        australia, "raw_probability_state_2", "australia_suspect_hepatobiliary_cases", "model_australia_cases"
    )

    old_jader = pd.read_csv(OLD / "jader_264/jader_264_drug_summary.csv").drop(
        columns=["compound_names", "state", "source_selected_expected_state"], errors="ignore"
    )
    jader = frame.merge(old_jader, on="analysis_active_moiety_id", validate="one_to_one")
    jader = jader.loc[jader["jan_identity_mapped"].eq(True)].copy()
    jader_fusion = fusion(
        jader, "raw_probability_state_2", "jader_suspect_narrow_hepatic_reports", "model_jader_count"
    )
    jader_scores = [
        "raw_probability_state_2", "jader_suspect_narrow_hepatic_reports",
        "jader_suspect_narrow_hepatic_proportion", "jader_suspect_reports", jader_fusion,
    ]

    result = {
        "analysis_id": "external_validations_264_full_feature_upgrade_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "formal_target_n": 264,
        "primary_model": "source-selected full CatBoost depth 5",
        "livertox": {
            "role": "independent clinical-knowledge validation using standard unambiguous grades",
            "n": len(liver),
            "grade_counts": {str(key): int(value) for key, value in liver["livertox_grade"].value_counts().sort_index().items()},
            "state_counts": {str(key): int(value) for key, value in liver["external_state"].value_counts().sort_index().items()},
            "model_metrics": liver_models,
            "transparent_score_metrics": liver_scores,
            "paired_state_stratified_bootstrap": liver_bootstrap(liver),
            "boundary": "LiverTox grades are an independent drug-knowledge reference, not patient outcomes.",
        },
        "canada": {
            "role": "primary independent national spontaneous-report replication and review-ranking evidence",
            "n": len(canada),
            "suspect_report_covered_n": int(canada["has_suspect_report"].sum()),
            "suspect_hepatic_covered_n": int(canada["has_suspect_hepatic_report"].sum()),
            "metrics": {score: score_metrics(canada, score) for score in canada_scores},
            "ranking_utility": {score: rank_yield(canada, score) for score in canada_scores},
            "boundary": "Canada supplies independent reporting evidence; it is not an independent clinical outcome.",
        },
        "australia": {
            "role": "third-country suspect hepatobiliary case-ranking support",
            "mapped_n": len(australia),
            "state_counts": {str(key): int(value) for key, value in australia["state"].value_counts().sort_index().items()},
            "metrics": {
                score: score_metrics(australia, score)
                for score in ("australia_suspect_hepatobiliary_cases", "raw_probability_state_2", australia_fusion)
            },
            "ranking_utility": {
                score: rank_yield(australia, score)
                for score in ("australia_suspect_hepatobiliary_cases", "raw_probability_state_2", australia_fusion)
            },
            "boundary": "Only uniquely name-mapped drugs are analysed; unmapped drugs are not treated as zero.",
        },
        "jader": {
            "role": "complete quarterly Japanese report source within the authoritative JAN-mapped drug universe",
            "mapped_n": len(jader),
            "unmapped_n": 264 - len(jader),
            "state_counts": {str(key): int(value) for key, value in jader["state"].value_counts().sort_index().items()},
            "metrics": {score: score_metrics(jader, score) for score in jader_scores},
            "ranking_utility": {score: rank_yield(jader, score) for score in jader_scores},
            "model_external_signal_spearman": {
                "hepatic_count": float(spearmanr(jader["model_expected_state"], jader["jader_suspect_narrow_hepatic_reports"]).statistic),
                "hepatic_proportion": float(spearmanr(jader["model_expected_state"], jader["jader_suspect_narrow_hepatic_proportion"]).statistic),
                "total_reports": float(spearmanr(jader["model_expected_state"], jader["jader_suspect_reports"]).statistic),
            },
            "boundary": (
                f"The source is complete for {len(jader)} authoritative JAN identities, but not for all 264; "
                f"the {264 - len(jader)} unmapped drugs are not zero-filled."
            ),
        },
        "common_boundary": "Associations and fixed-budget prioritization only; not incidence, causality, treatment effect, or regulatory action.",
    }
    atomic_json(result, OUTPUT / "external_validation_report_v2.json")
    atomic_parquet(liver, OUTPUT / "external_livertox_264.parquet")
    atomic_parquet(canada, OUTPUT / "external_canada_264.parquet")
    atomic_parquet(australia, OUTPUT / "external_australia_mapped.parquet")
    atomic_parquet(jader, OUTPUT / "external_jader_jan_mapped.parquet")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
