#!/usr/bin/env python
"""Source-only benchmark of 101 prespecified three-state DILI model pipelines.

The registry adapts the selector-to-learner construction used in two published
"101-model" survival studies to this study's three-state drug-level endpoint.
It never reads the 264-drug target matrix or target labels. The currently
frozen CatBoost model remains the manuscript's primary model; this benchmark is
an expanded source-cohort robustness analysis, not a second target-driven
selection exercise.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from interpret.glassbox import ExplainableBoostingClassifier


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT").is_dir()
)
PRIMARY_ROOT = (
    WORKSPACE
    / "02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2"
)
PRIMARY_OUTPUT = PRIMARY_ROOT / "outputs"
SOURCE_PATH = PRIMARY_OUTPUT / "source_feature_matrix.parquet"
MANIFEST_PATH = PRIMARY_OUTPUT / "feature_matrix_manifest.json"
PRIMARY_RANKING_PATH = PRIMARY_OUTPUT / "source_model_ranking.csv"
OUTPUT = ROOT / "outputs"

SEED = 20260826
STATES = 3

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass(frozen=True)
class Candidate:
    candidate_id: int
    name: str
    entry_scheme: str
    learner: str
    construction: str


DIRECT_SPECS = [
    ("direct_full_l2_multinomial", "full", "l2"),
    ("direct_full_elastic_net", "full", "enet"),
    ("direct_full_catboost", "full", "catboost"),
    ("direct_full_xgboost", "full", "xgboost"),
    ("direct_full_lightgbm", "full", "lightgbm"),
    ("direct_full_hist_gradient", "full", "hist"),
    ("direct_full_extra_trees", "full", "extra"),
    ("direct_full_random_forest", "full", "rf"),
    ("direct_full_ebm", "full", "ebm"),
    ("direct_full_rbf_svm", "full", "svm"),
    ("direct_dynamic_tabpfn", "core_pv_dynamic", "tabpfn"),
]

ENTRY_SCHEMES = [
    "core",
    "core_pv",
    "core_pv_phenotype",
    "core_pv_context",
    "core_pv_dynamic",
    "full_no_dynamic",
    "fold_l1",
    "fold_mutual_info_32",
    "fold_extra_trees_32",
]

LEARNERS = [
    "l2",
    "enet",
    "catboost",
    "xgboost",
    "lightgbm",
    "hist",
    "extra",
    "rf",
    "ebm",
    "svm",
]


def build_registry() -> list[Candidate]:
    registry: list[Candidate] = []
    for name, scheme, learner in DIRECT_SPECS:
        registry.append(Candidate(len(registry) + 1, name, scheme, learner, "direct"))
    for scheme in ENTRY_SCHEMES:
        for learner in LEARNERS:
            registry.append(
                Candidate(
                    len(registry) + 1,
                    f"{scheme}__{learner}",
                    scheme,
                    learner,
                    "entry_scheme_x_learner",
                )
            )
    if len(registry) != 101:
        raise RuntimeError(f"Registry must contain exactly 101 pipelines, found {len(registry)}")
    names = [candidate.name for candidate in registry]
    if len(set(names)) != len(names):
        raise RuntimeError("Candidate names are not unique")
    return registry


def combined(blocks: dict[str, list[str]], *names: str) -> list[str]:
    return sorted(set(sum((blocks[name] for name in names), [])))


def feature_schemes(blocks: dict[str, list[str]]) -> dict[str, list[str]]:
    full = combined(blocks, "core", "pv", "dynamic", "context", "phenotype")
    return {
        "core": combined(blocks, "core"),
        "core_pv": combined(blocks, "core", "pv"),
        "core_pv_phenotype": combined(blocks, "core", "pv", "phenotype"),
        "core_pv_context": combined(blocks, "core", "pv", "context"),
        "core_pv_dynamic": combined(blocks, "core", "pv", "dynamic"),
        "full_no_dynamic": combined(blocks, "core", "pv", "context", "phenotype"),
        "full": full,
        "fold_l1": full,
        "fold_mutual_info_32": full,
        "fold_extra_trees_32": full,
    }


def ensure_probability(probability: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability, dtype=float)
    probability = np.clip(probability, 1e-10, 1.0)
    return probability / probability.sum(axis=1, keepdims=True)


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if np.unique(y).size == 2 else float("nan")


def safe_ap(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score)) if np.unique(y).size == 2 else float("nan")


def metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = ensure_probability(probability)
    observed_cdf = np.column_stack([y <= 0, y <= 1])
    predicted_cdf = np.cumsum(probability, axis=1)[:, :2]
    expected = probability @ np.arange(STATES, dtype=float)
    any_y = (y >= 1).astype(int)
    any_p = probability[:, 1:].sum(axis=1)
    concerned = y >= 1
    definite_y = (y[concerned] == 2).astype(int)
    definite_p = probability[concerned, 2] / probability[concerned, 1:].sum(axis=1)
    rho = spearmanr(y, expected).statistic
    return {
        "ranked_probability_score": float(np.mean(np.square(observed_cdf - predicted_cdf))),
        "ordinal_log_loss": float(log_loss(y, probability, labels=[0, 1, 2])),
        "expected_state_spearman": float(rho if np.isfinite(rho) else 0.0),
        "any_auc": safe_auc(any_y, any_p),
        "any_ap": safe_ap(any_y, any_p),
        "definite_conditional_auc": safe_auc(definite_y, definite_p),
        "definite_conditional_ap": safe_ap(definite_y, definite_p),
    }


def select_fold_features(
    scheme: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> np.ndarray:
    feature_count = X_train.shape[1]
    if not scheme.startswith("fold_"):
        return np.arange(feature_count, dtype=int)
    if scheme == "fold_mutual_info_32":
        importance = mutual_info_classif(X_train, y_train, random_state=seed)
        return np.argsort(-importance, kind="stable")[: min(32, feature_count)]
    if scheme == "fold_extra_trees_32":
        selector = ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=8,
            max_features=0.65,
            random_state=seed,
            n_jobs=-1,
        )
        selector.fit(X_train, y_train)
        return np.argsort(-selector.feature_importances_, kind="stable")[: min(32, feature_count)]
    if scheme == "fold_l1":
        selector = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.05,
                        penalty="l1",
                        solver="saga",
                        max_iter=5000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        selector.fit(X_train, y_train)
        importance = np.max(np.abs(selector.named_steps["model"].coef_), axis=0)
        selected = np.flatnonzero(importance > 1e-12)
        ordered = np.argsort(-importance, kind="stable")
        if len(selected) < min(16, feature_count):
            selected = ordered[: min(16, feature_count)]
        elif len(selected) > 64:
            selected = ordered[:64]
        return np.asarray(selected, dtype=int)
    raise ValueError(f"Unknown entry scheme: {scheme}")


def build_model(learner: str, seed: int) -> Any:
    if learner == "l2":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=0.05, max_iter=5000, random_state=seed)),
            ]
        )
    if learner == "enet":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.05,
                        penalty="elasticnet",
                        l1_ratio=0.5,
                        solver="saga",
                        max_iter=5000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if learner == "catboost":
        return CatBoostClassifier(
            iterations=450,
            depth=5,
            learning_rate=0.035,
            l2_leaf_reg=8.0,
            random_seed=seed,
            loss_function="MultiClass",
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
    if learner == "xgboost":
        return XGBClassifier(
            n_estimators=450,
            max_depth=2,
            learning_rate=0.035,
            min_child_weight=8,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_lambda=10.0,
            reg_alpha=0.2,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    if learner == "lightgbm":
        return LGBMClassifier(
            n_estimators=450,
            learning_rate=0.025,
            num_leaves=9,
            max_depth=4,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_lambda=10.0,
            reg_alpha=0.2,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
    if learner == "hist":
        return HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=350,
            max_leaf_nodes=9,
            max_depth=4,
            min_samples_leaf=30,
            l2_regularization=8.0,
            random_state=seed,
        )
    if learner == "extra":
        return ExtraTreesClassifier(
            n_estimators=800,
            min_samples_leaf=8,
            max_features=0.65,
            random_state=seed,
            n_jobs=-1,
        )
    if learner == "rf":
        return RandomForestClassifier(
            n_estimators=800,
            min_samples_leaf=8,
            max_features=0.65,
            random_state=seed,
            n_jobs=-1,
        )
    if learner == "ebm":
        return ExplainableBoostingClassifier(
            interactions=5,
            max_bins=32,
            learning_rate=0.025,
            max_rounds=450,
            outer_bags=8,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        )
    if learner == "svm":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma="scale",
                        probability=True,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if learner == "tabpfn":
        cache = PRIMARY_ROOT / "cache/tabpfn"
        os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(cache.resolve()))
        os.environ.setdefault("TABPFN_MODEL_VERSION", "v2")
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(
            n_estimators=1,
            device="cpu",
            fit_mode="low_memory",
            random_state=seed,
            show_progress_bar=False,
        )
    raise ValueError(f"Unknown learner: {learner}")


def write_registry(registry: list[Candidate], schemes: dict[str, list[str]]) -> None:
    rows = []
    for candidate in registry:
        fixed_count = None if candidate.entry_scheme.startswith("fold_") else len(schemes[candidate.entry_scheme])
        row = asdict(candidate)
        row["fixed_feature_count"] = fixed_count
        row["fold_local_selection"] = candidate.entry_scheme.startswith("fold_")
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT / "candidate_registry_101.csv", index=False, encoding="utf-8-sig")


def run(repeats: int, folds: int, limit: int | None) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    schemes = feature_schemes(manifest["blocks"])
    registry = build_registry()
    write_registry(registry, schemes)
    if limit is not None:
        registry = registry[:limit]

    full_columns = schemes["full"]
    source = pd.read_parquet(
        SOURCE_PATH,
        columns=["analysis_active_moiety_id", "state", *full_columns],
    )
    y = source["state"].to_numpy(dtype=int)
    prediction_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    selector_cache: dict[tuple[str, int, int], np.ndarray] = {}

    for candidate in registry:
        entry_columns = schemes[candidate.entry_scheme]
        X_entry = source[entry_columns].to_numpy(dtype=float)
        sums = np.zeros((len(source), STATES), dtype=float)
        counts = np.zeros(len(source), dtype=int)
        selected_counts: list[int] = []
        for repeat in range(repeats):
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED + repeat)
            for fold, (fit_index, test_index) in enumerate(splitter.split(X_entry, y)):
                scheme_index = ENTRY_SCHEMES.index(candidate.entry_scheme) if candidate.entry_scheme in ENTRY_SCHEMES else 99
                selector_seed = SEED + scheme_index * 10_000 + repeat * 100 + fold
                selector_key = (candidate.entry_scheme, repeat, fold)
                if selector_key not in selector_cache:
                    selector_cache[selector_key] = select_fold_features(
                        candidate.entry_scheme,
                        X_entry[fit_index],
                        y[fit_index],
                        selector_seed,
                    )
                local_indices = selector_cache[selector_key]
                selected_counts.append(len(local_indices))
                model_seed = SEED + candidate.candidate_id * 1000 + repeat * 10 + fold
                model = build_model(candidate.learner, model_seed)
                model.fit(X_entry[fit_index][:, local_indices], y[fit_index])
                probability = ensure_probability(model.predict_proba(X_entry[test_index][:, local_indices]))
                sums[test_index] += probability
                counts[test_index] += 1
                selected_names = [entry_columns[index] for index in local_indices]
                fold_rows.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "model": candidate.name,
                        "entry_scheme": candidate.entry_scheme,
                        "learner": candidate.learner,
                        "repeat": repeat,
                        "fold": fold,
                        "selected_feature_count": len(local_indices),
                        "selected_features_json": json.dumps(selected_names, ensure_ascii=False),
                        **metrics(y[test_index], probability),
                    }
                )
        if not np.all(counts == repeats):
            raise RuntimeError(f"OOF coverage failure for {candidate.name}")
        probability = sums / counts[:, None]
        candidate_metrics = metrics(y, probability)
        candidate_folds = [row for row in fold_rows if row["candidate_id"] == candidate.candidate_id]
        ranking_rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "model": candidate.name,
                "construction": candidate.construction,
                "entry_scheme": candidate.entry_scheme,
                "learner": candidate.learner,
                "median_selected_features": float(np.median(selected_counts)),
                "min_selected_features": int(min(selected_counts)),
                "max_selected_features": int(max(selected_counts)),
                "fold_rps_sd": float(
                    np.std([row["ranked_probability_score"] for row in candidate_folds], ddof=1)
                ),
                "fold_rps_worst": float(
                    max(row["ranked_probability_score"] for row in candidate_folds)
                ),
                **candidate_metrics,
            }
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "analysis_active_moiety_id": source["analysis_active_moiety_id"],
                    "state": y,
                    "candidate_id": candidate.candidate_id,
                    "model": candidate.name,
                    "probability_state_0": probability[:, 0],
                    "probability_state_1": probability[:, 1],
                    "probability_state_2": probability[:, 2],
                }
            )
        )
        print(
            f"[{candidate.candidate_id:03d}/{len(registry):03d}] {candidate.name}: "
            f"RPS={candidate_metrics['ranked_probability_score']:.6f} "
            f"logloss={candidate_metrics['ordinal_log_loss']:.6f}",
            flush=True,
        )

    ranking = pd.DataFrame(ranking_rows).sort_values(
        ["ranked_probability_score", "ordinal_log_loss", "fold_rps_sd", "median_selected_features", "model"]
    ).reset_index(drop=True)
    ranking["source_rank"] = np.arange(1, len(ranking) + 1)
    best = ranking.iloc[0]
    best_se = float(best["fold_rps_sd"] / math.sqrt(repeats * folds))
    one_se_threshold = float(best["ranked_probability_score"] + best_se)
    within = ranking.loc[ranking["ranked_probability_score"] <= one_se_threshold].copy()
    learner_complexity = {
        "l2": 1,
        "enet": 2,
        "ebm": 3,
        "hist": 4,
        "rf": 5,
        "extra": 6,
        "svm": 7,
        "lightgbm": 8,
        "xgboost": 9,
        "catboost": 10,
        "tabpfn": 11,
    }
    within["learner_complexity"] = within["learner"].map(learner_complexity)
    one_se = within.sort_values(
        ["median_selected_features", "learner_complexity", "ranked_probability_score", "model"]
    ).iloc[0]

    primary_reference: dict[str, Any] | None = None
    if PRIMARY_RANKING_PATH.exists():
        primary = pd.read_csv(PRIMARY_RANKING_PATH)
        matched = primary.loc[primary["model"].eq("catboost_full_d5")]
        if not matched.empty:
            primary_reference = matched.iloc[0].to_dict()

    pd.concat(prediction_rows, ignore_index=True).to_parquet(
        OUTPUT / "source_101_pipeline_oof_predictions.parquet", index=False
    )
    pd.DataFrame(fold_rows).to_parquet(OUTPUT / "source_101_pipeline_fold_metrics.parquet", index=False)
    ranking.to_csv(OUTPUT / "source_101_pipeline_ranking.csv", index=False, encoding="utf-8-sig")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_role": "source-only expanded robustness benchmark; not a replacement target selection",
        "registry_size": len(build_registry()),
        "pipelines_executed": len(registry),
        "source_rows": len(source),
        "source_state_counts": source["state"].value_counts().sort_index().to_dict(),
        "target_files_read": False,
        "target_labels_read": False,
        "repeats": repeats,
        "folds": folds,
        "primary_rule": "minimum averaged repeated source OOF ranked probability score",
        "best_pipeline": best.to_dict(),
        "one_se_rule": {
            "threshold": one_se_threshold,
            "best_fold_se": best_se,
            "selected_pipeline": one_se.to_dict(),
        },
        "current_frozen_primary_reference": primary_reference,
        "interpretation_boundary": (
            "The 264-drug target has already been evaluated in the main study and is not used here. "
            "Any new source winner cannot restore a fresh frozen target claim; the existing CatBoost "
            "remains primary unless a future untouched validation cohort is available."
        ),
    }
    (OUTPUT / "source_101_pipeline_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    registry = build_registry()
    write_registry(registry, feature_schemes(manifest["blocks"]))
    if args.registry_only:
        print(json.dumps({"registry_size": len(registry), "output": str(OUTPUT)}, indent=2))
        return
    run(args.repeats, args.folds, args.limit)


if __name__ == "__main__":
    main()
