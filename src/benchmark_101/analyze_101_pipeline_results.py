from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "data/benchmark_101_outputs"
OOF_PATH = OUTPUTS / "source_101_pipeline_oof_predictions.parquet"
RANKING_PATH = OUTPUTS / "source_101_pipeline_ranking.csv"
REPORT_PATH = OUTPUTS / "source_101_pipeline_report.json"
PAIRWISE_PATH = OUTPUTS / "paired_bootstrap_comparisons.json"


def per_drug_rps(frame: pd.DataFrame) -> np.ndarray:
    probabilities = frame[
        ["probability_state_0", "probability_state_1", "probability_state_2"]
    ].to_numpy()
    states = frame["state"].to_numpy()
    predicted_cumulative = np.cumsum(probabilities, axis=1)[:, :2]
    observed_cumulative = np.column_stack((states <= 0, states <= 1)).astype(float)
    return np.mean((predicted_cumulative - observed_cumulative) ** 2, axis=1)


def main() -> None:
    oof = pd.read_parquet(OOF_PATH)
    ranking = pd.read_csv(RANKING_PATH)
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert ranking.shape[0] == 101
    assert ranking["model"].nunique() == 101
    assert ranking["candidate_id"].nunique() == 101
    assert oof.shape[0] == 101 * 812
    assert report["target_files_read"] is False
    assert report["target_labels_read"] is False

    models = [
        "full_no_dynamic__catboost",
        "direct_full_catboost",
        "fold_l1__ebm",
    ]
    frames = {
        model: oof.loc[oof["model"] == model].sort_values(
            "analysis_active_moiety_id"
        )
        for model in models
    }
    reference_ids = frames[models[0]]["analysis_active_moiety_id"].to_numpy()
    for model, frame in frames.items():
        assert frame.shape[0] == 812, model
        assert np.array_equal(
            reference_ids, frame["analysis_active_moiety_id"].to_numpy()
        ), model

    states = frames[models[0]]["state"].to_numpy()
    strata = [np.flatnonzero(states == state) for state in np.unique(states)]
    losses = {model: per_drug_rps(frame) for model, frame in frames.items()}

    rng = np.random.default_rng(20260826)
    bootstrap_replicates = 10_000
    comparisons = []
    for comparator in models[1:]:
        difference = losses[models[0]] - losses[comparator]
        bootstrap = np.empty(bootstrap_replicates)
        for replicate in range(bootstrap_replicates):
            sample = np.concatenate(
                [rng.choice(indices, len(indices), replace=True) for indices in strata]
            )
            bootstrap[replicate] = difference[sample].mean()
        low, median, high = np.quantile(bootstrap, [0.025, 0.5, 0.975])
        comparisons.append(
            {
                "reference": models[0],
                "comparator": comparator,
                "delta_rps_reference_minus_comparator": float(difference.mean()),
                "bootstrap_95_ci": [float(low), float(high)],
                "bootstrap_median": float(median),
                "bootstrap_probability_reference_lower_rps": float(
                    np.mean(bootstrap < 0)
                ),
                "bootstrap_replicates": bootstrap_replicates,
                "sampling": "stratified paired bootstrap by observed three-state outcome",
            }
        )

    payload = {
        "integrity": {
            "ranking_rows": int(ranking.shape[0]),
            "unique_candidate_ids": int(ranking["candidate_id"].nunique()),
            "unique_model_names": int(ranking["model"].nunique()),
            "oof_rows": int(oof.shape[0]),
            "target_files_read": report["target_files_read"],
            "target_labels_read": report["target_labels_read"],
        },
        "comparisons": comparisons,
    }
    PAIRWISE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
