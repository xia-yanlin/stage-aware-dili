#!/usr/bin/env python
"""Source-only CatBoost block ablation and OOF permutation importance."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
LOCAL = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2/scripts"
if str(LOCAL) not in sys.path:
    sys.path.insert(0, str(LOCAL))

from run_model_benchmark import (
    BOOTSTRAPS,
    Candidate,
    FOLDS,
    REPEATS,
    SEED,
    atomic_json,
    atomic_parquet,
    ensure_probability,
    fit_model,
    metrics,
    paired_source_bootstrap,
)


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
SOURCE = OUTPUT / "source_feature_matrix.parquet"
MANIFEST = OUTPUT / "feature_matrix_manifest.json"
OOF = OUTPUT / "source_repeated_oof_predictions.parquet"


def combined(blocks: dict[str, list[str]], *names: str) -> list[str]:
    return sorted(set(sum((blocks[name] for name in names), [])))


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    blocks: dict[str, list[str]] = manifest["blocks"]
    sets = {
        "core": combined(blocks, "core"),
        "core_pv": combined(blocks, "core", "pv"),
        "core_pv_dynamic": combined(blocks, "core", "pv", "dynamic"),
        "core_pv_context": combined(blocks, "core", "pv", "context"),
        "core_pv_phenotype": combined(blocks, "core", "pv", "phenotype"),
        "full_no_dynamic": combined(blocks, "core", "pv", "context", "phenotype"),
        "full_no_context": combined(blocks, "core", "pv", "dynamic", "phenotype"),
        "full_no_phenotype": combined(blocks, "core", "pv", "dynamic", "context"),
        "full": combined(blocks, "core", "pv", "dynamic", "context", "phenotype"),
    }
    source = pd.read_parquet(SOURCE, columns=["analysis_active_moiety_id", "state", *sets["full"]])
    y = source["state"].to_numpy(int)
    existing = pd.read_parquet(OOF)
    full_existing = existing.loc[existing["model"].eq("catboost_full_d5")].sort_values("analysis_active_moiety_id")
    full_probability = full_existing[[f"probability_state_{state}" for state in range(3)]].to_numpy(float)
    prediction_frames = [full_existing.assign(feature_set="full")]
    rows: list[dict[str, Any]] = [{"feature_set": "full", "feature_count": len(sets["full"]), **metrics(y, full_probability)}]

    for set_index, (set_name, columns) in enumerate(sets.items()):
        if set_name == "full":
            continue
        X = source[columns].to_numpy(float)
        sums = np.zeros((len(source), 3), dtype=float)
        counts = np.zeros(len(source), dtype=int)
        for repeat in range(REPEATS):
            splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
            for fold, (fit_index, test_index) in enumerate(splitter.split(X, y)):
                candidate = Candidate(f"catboost_d5_{set_name}", "catboost", set_name, 5)
                model = fit_model(
                    candidate, columns, X[fit_index], y[fit_index],
                    SEED + 100_000 + set_index * 1000 + repeat * 10 + fold,
                )
                sums[test_index] += ensure_probability(model.predict_proba(X[test_index]))
                counts[test_index] += 1
        probability = sums / counts[:, None]
        values = metrics(y, probability)
        rows.append({"feature_set": set_name, "feature_count": len(columns), **values})
        prediction_frames.append(pd.DataFrame({
            "analysis_active_moiety_id": source["analysis_active_moiety_id"],
            "state": y,
            "model": f"catboost_d5_{set_name}",
            "probability_state_0": probability[:, 0],
            "probability_state_1": probability[:, 1],
            "probability_state_2": probability[:, 2],
            "feature_set": set_name,
        }))
        print(f"{set_name}: RPS={values['ranked_probability_score']:.6f}", flush=True)

    ranking = pd.DataFrame(rows).sort_values("ranked_probability_score").reset_index(drop=True)
    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    bootstrap = {}
    for set_name in sets:
        if set_name == "full":
            continue
        comparator = all_predictions.loc[all_predictions["feature_set"].eq(set_name)].sort_values("analysis_active_moiety_id")
        comparator_probability = comparator[[f"probability_state_{state}" for state in range(3)]].to_numpy(float)
        bootstrap[set_name] = paired_source_bootstrap(y, full_probability, comparator_probability, BOOTSTRAPS)

    # One complete 5-fold pass supplies held-out permutation importance.  The
    # same shuffled test column is used for every model-independent metric.
    columns = sets["full"]
    X = source[columns].to_numpy(float)
    base = np.zeros((len(source), 3), dtype=float)
    permuted = {column: np.zeros((len(source), 3), dtype=float) for column in columns}
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (fit_index, test_index) in enumerate(splitter.split(X, y)):
        candidate = Candidate("catboost_full_d5", "catboost", "full", 5)
        model = fit_model(candidate, columns, X[fit_index], y[fit_index], SEED + 200_000 + fold)
        base[test_index] = ensure_probability(model.predict_proba(X[test_index]))
        for column_index, column in enumerate(columns):
            changed = X[test_index].copy()
            rng = np.random.default_rng(SEED + fold * 10_000 + column_index)
            changed[:, column_index] = changed[rng.permutation(len(test_index)), column_index]
            permuted[column][test_index] = ensure_probability(model.predict_proba(changed))
        print(f"permutation fold {fold + 1}/{FOLDS}", flush=True)
    base_rps = metrics(y, base)["ranked_probability_score"]
    importance_rows = []
    membership = {feature: block for block, features in blocks.items() for feature in features}
    for column in columns:
        changed_rps = metrics(y, permuted[column])["ranked_probability_score"]
        importance_rows.append({
            "feature": column,
            "block": membership[column],
            "oof_permutation_delta_rps": changed_rps - base_rps,
            "base_rps": base_rps,
            "permuted_rps": changed_rps,
        })
    importance = pd.DataFrame(importance_rows).sort_values("oof_permutation_delta_rps", ascending=False)
    block_importance = importance.groupby("block", as_index=False)["oof_permutation_delta_rps"].agg(
        sum_delta="sum", positive_sum=lambda value: value.clip(lower=0).sum(), max_delta="max"
    ).sort_values("positive_sum", ascending=False)

    atomic_parquet(all_predictions, OUTPUT / "source_catboost_block_ablation_oof.parquet")
    ranking.to_csv(OUTPUT / "source_catboost_block_ablation.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(OUTPUT / "source_catboost_oof_permutation_importance.csv", index=False, encoding="utf-8-sig")
    block_importance.to_csv(OUTPUT / "source_catboost_block_importance.csv", index=False, encoding="utf-8-sig")
    report = {
        "full_model_rps": float(metrics(y, full_probability)["ranked_probability_score"]),
        "ablation_ranking": ranking.to_dict(orient="records"),
        "paired_bootstrap_full_vs_ablation": bootstrap,
        "permutation_base_one_repeat_rps": base_rps,
        "top_30_features": importance.head(30).to_dict(orient="records"),
        "block_permutation_importance": block_importance.to_dict(orient="records"),
    }
    atomic_json(report, OUTPUT / "feature_ablation_report.json")
    print(json.dumps({"ablation": ranking[["feature_set", "ranked_probability_score"]].to_dict(orient="records"), "top_features": importance.head(15).to_dict(orient="records")}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
