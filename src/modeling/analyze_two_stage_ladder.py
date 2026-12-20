from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data/modeling_outputs"
INPUT_PATH = OUTPUT_DIR / "source_repeated_oof_predictions.parquet"
OUTPUT_PATH = OUTPUT_DIR / "two_stage_model_ladder_bootstrap.json"

MODEL_LABELS = {
    "legacy_rate_then_count": "rate-then-count two-stage logistic model",
    "continuation_catboost_full": "two-stage CatBoost with all features",
    "catboost_full_d5": "direct three-state CatBoost with all features",
}


def per_drug_rps(frame: pd.DataFrame) -> np.ndarray:
    y = frame["state"].to_numpy(int)
    probabilities = frame[
        ["probability_state_0", "probability_state_1", "probability_state_2"]
    ].to_numpy(float)
    cumulative_prediction = np.cumsum(probabilities, axis=1)[:, :2]
    cumulative_observation = np.column_stack((y <= 0, y <= 1)).astype(float)
    return np.mean((cumulative_prediction - cumulative_observation) ** 2, axis=1)


def main() -> None:
    predictions = pd.read_parquet(INPUT_PATH)
    frames = {
        model: predictions.loc[predictions["model"].eq(model)]
        .sort_values("analysis_active_moiety_id")
        .reset_index(drop=True)
        for model in MODEL_LABELS
    }
    ids = frames["legacy_rate_then_count"]["analysis_active_moiety_id"].to_numpy()
    states = frames["legacy_rate_then_count"]["state"].to_numpy(int)
    for model, frame in frames.items():
        assert frame.shape[0] == 812, model
        assert np.array_equal(ids, frame["analysis_active_moiety_id"].to_numpy()), model
        assert np.array_equal(states, frame["state"].to_numpy(int)), model

    losses = {model: per_drug_rps(frame) for model, frame in frames.items()}
    strata = [np.flatnonzero(states == state) for state in np.unique(states)]
    rng = np.random.default_rng(20260826)
    replicates = 10_000
    comparisons = [
        ("legacy_rate_then_count", "continuation_catboost_full"),
        ("continuation_catboost_full", "catboost_full_d5"),
        ("legacy_rate_then_count", "catboost_full_d5"),
    ]
    results = []
    for simpler, more_flexible in comparisons:
        delta = losses[simpler] - losses[more_flexible]
        bootstrap = np.empty(replicates)
        for replicate in range(replicates):
            sample = np.concatenate(
                [rng.choice(indices, len(indices), replace=True) for indices in strata]
            )
            bootstrap[replicate] = delta[sample].mean()
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        results.append(
            {
                "simpler_model": simpler,
                "simpler_label": MODEL_LABELS[simpler],
                "more_flexible_model": more_flexible,
                "more_flexible_label": MODEL_LABELS[more_flexible],
                "simpler_rps": float(losses[simpler].mean()),
                "more_flexible_rps": float(losses[more_flexible].mean()),
                "absolute_rps_reduction": float(delta.mean()),
                "relative_rps_reduction": float(delta.mean() / losses[simpler].mean()),
                "bootstrap_95_ci": [float(low), float(high)],
                "probability_reduction_positive": float(np.mean(bootstrap > 0)),
                "bootstrap_replicates": replicates,
                "sampling": "paired stratified bootstrap by observed three-state outcome",
            }
        )

    payload = {
        "source_rows": 812,
        "state_counts": pd.Series(states).value_counts().sort_index().to_dict(),
        "metric": "ranked probability score; lower is better",
        "comparisons": results,
    }
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
