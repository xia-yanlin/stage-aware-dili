#!/usr/bin/env python
"""Fair source-only model selection and locked 264-drug target evaluation.

Run ``screen`` first.  It reads target feature columns but never target labels,
selects a model solely by repeated source OOF ranked probability score, applies
source-only temperature scaling and label-blind prior-shift adjustment, and
writes a label-blind prediction checkpoint.  Run ``evaluate`` only after that
checkpoint exists to calculate target metrics and ranking utility.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from interpret.glassbox import ExplainableBoostingClassifier


WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
SOURCE_PATH = OUTPUT / "source_feature_matrix.parquet"
TARGET_PATH = OUTPUT / "target_feature_matrix.parquet"
MANIFEST_PATH = OUTPUT / "feature_matrix_manifest.json"

SEED = 20260826
REPEATS = 5
FOLDS = 5
STATES = 3
BOOTSTRAPS = 2000


def atomic_json(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def ensure_probability(probability: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability, float)
    probability = np.clip(probability, 1e-10, 1.0)
    return probability / probability.sum(axis=1, keepdims=True)


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if np.unique(y).size == 2 else float("nan")


def safe_ap(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score)) if np.unique(y).size == 2 else float("nan")


def ece(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        selected = (probability >= left) & (probability < right if right < 1 else probability <= right)
        if selected.any():
            value += float(selected.mean()) * abs(float(y[selected].mean() - probability[selected].mean()))
    return float(value)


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
        "multiclass_brier": float(np.mean(np.sum(np.square(probability - np.eye(3)[y]), axis=1))),
        "expected_state_spearman": float(rho if np.isfinite(rho) else 0.0),
        "any_auc": safe_auc(any_y, any_p),
        "any_ap": safe_ap(any_y, any_p),
        "any_brier": float(np.mean(np.square(any_y - any_p))),
        "any_ece": ece(any_y, any_p),
        "definite_conditional_auc": safe_auc(definite_y, definite_p),
        "definite_conditional_ap": safe_ap(definite_y, definite_p),
        "definite_conditional_brier": float(np.mean(np.square(definite_y - definite_p))),
        "definite_conditional_ece": ece(definite_y, definite_p),
    }


def continuation(any_probability: np.ndarray, definite_probability: np.ndarray) -> np.ndarray:
    return ensure_probability(
        np.column_stack(
            [
                1.0 - any_probability,
                any_probability * (1.0 - definite_probability),
                any_probability * definite_probability,
            ]
        )
    )


class LegacyContinuation:
    def __init__(self, any_index: int, definite_index: int, seed: int):
        self.any_index = any_index
        self.definite_index = definite_index
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LegacyContinuation":
        self.any_model = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=5000, random_state=self.seed)),
        ])
        self.definite_model = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=5000, random_state=self.seed + 1)),
        ])
        self.any_model.fit(X[:, [self.any_index]], (y >= 1).astype(int))
        concerned = y >= 1
        self.definite_model.fit(X[concerned][:, [self.definite_index]], (y[concerned] == 2).astype(int))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return continuation(
            self.any_model.predict_proba(X[:, [self.any_index]])[:, 1],
            self.definite_model.predict_proba(X[:, [self.definite_index]])[:, 1],
        )


class CatBoostContinuation:
    def __init__(self, seed: int):
        self.seed = seed

    def _model(self, seed: int) -> CatBoostClassifier:
        return CatBoostClassifier(
            iterations=350,
            depth=4,
            learning_rate=0.035,
            l2_leaf_reg=7.0,
            random_seed=seed,
            loss_function="Logloss",
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CatBoostContinuation":
        self.any_model = self._model(self.seed)
        self.definite_model = self._model(self.seed + 1)
        self.any_model.fit(X, (y >= 1).astype(int))
        concerned = y >= 1
        self.definite_model.fit(X[concerned], (y[concerned] == 2).astype(int))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return continuation(
            self.any_model.predict_proba(X)[:, 1],
            self.definite_model.predict_proba(X)[:, 1],
        )


class StageMixtureLogistic:
    """Smooth early/mature mixture with source-derived maturity gating."""

    def __init__(self, maturity_index: int, seed: int):
        self.maturity_index = maturity_index
        self.seed = seed

    def gate(self, X: np.ndarray) -> np.ndarray:
        z = (X[:, self.maturity_index] - self.center) / self.scale
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StageMixtureLogistic":
        values = X[:, self.maturity_index]
        self.center = float(np.median(values))
        self.scale = float(max(np.subtract(*np.percentile(values, [75, 25])), 0.25))
        gate = self.gate(X)
        self.early = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.15, max_iter=5000, random_state=self.seed)),
        ])
        self.mature = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.15, max_iter=5000, random_state=self.seed + 1)),
        ])
        self.early.fit(X, y, model__sample_weight=1.1 - gate)
        self.mature.fit(X, y, model__sample_weight=0.1 + gate)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        gate = self.gate(X)[:, None]
        return ensure_probability((1.0 - gate) * self.early.predict_proba(X) + gate * self.mature.predict_proba(X))


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    feature_set: str
    parameter: Any = None


def feature_sets(blocks: dict[str, list[str]]) -> dict[str, list[str]]:
    def combined(*names: str) -> list[str]:
        return sorted(set(sum((blocks[name] for name in names), [])))

    return {
        "rate": ["raw_dili_log_rate"],
        "count": ["log_observed_dili"],
        "ror": ["log_ror_haldane"],
        "core": combined("core"),
        "core_pv": combined("core", "pv"),
        "core_pv_dynamic": combined("core", "pv", "dynamic"),
        "full_no_phenotype": combined("core", "pv", "dynamic", "context"),
        "full": combined("core", "pv", "dynamic", "context", "phenotype"),
    }


CANDIDATES = [
    Candidate("legacy_rate_then_count", "legacy", "core"),
    Candidate("univariate_rate_multinomial", "logistic", "rate", 0.3),
    Candidate("univariate_count_multinomial", "logistic", "count", 0.3),
    Candidate("univariate_ror_multinomial", "logistic", "ror", 0.3),
    Candidate("multinomial_core", "logistic", "core", 0.3),
    Candidate("multinomial_core_pv", "logistic", "core_pv", 0.15),
    Candidate("multinomial_dynamic", "logistic", "core_pv_dynamic", 0.08),
    Candidate("multinomial_full", "logistic", "full", 0.05),
    Candidate("catboost_core", "catboost", "core", 3),
    Candidate("catboost_dynamic", "catboost", "core_pv_dynamic", 3),
    Candidate("catboost_full_d3", "catboost", "full", 3),
    Candidate("catboost_full_d5", "catboost", "full", 5),
    Candidate("xgboost_full", "xgboost", "full", None),
    Candidate("lightgbm_full", "lightgbm", "full", None),
    Candidate("hist_gradient_full", "hist", "full", None),
    Candidate("extra_trees_full", "extra", "full", None),
    Candidate("ebm_full", "ebm", "full", None),
    Candidate("tabpfn_dynamic", "tabpfn", "core_pv_dynamic", None),
    Candidate("stage_mixture_full", "stage_moe", "full", None),
    Candidate("continuation_catboost_full", "continuation_cat", "full", None),
]


def fit_model(candidate: Candidate, columns: list[str], X: np.ndarray, y: np.ndarray, seed: int) -> Any:
    if candidate.kind == "legacy":
        return LegacyContinuation(columns.index("raw_dili_log_rate"), columns.index("log_observed_dili"), seed).fit(X, y)
    if candidate.kind == "logistic":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=float(candidate.parameter), max_iter=5000, random_state=seed)),
        ])
    elif candidate.kind == "catboost":
        model = CatBoostClassifier(
            iterations=450,
            depth=int(candidate.parameter),
            learning_rate=0.035,
            l2_leaf_reg=8.0,
            random_seed=seed,
            loss_function="MultiClass",
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
    elif candidate.kind == "xgboost":
        model = XGBClassifier(
            n_estimators=450, max_depth=2, learning_rate=0.035,
            min_child_weight=8, subsample=0.85, colsample_bytree=0.75,
            reg_lambda=10.0, reg_alpha=0.2, objective="multi:softprob",
            eval_metric="mlogloss", random_state=seed, n_jobs=-1,
        )
    elif candidate.kind == "lightgbm":
        model = LGBMClassifier(
            n_estimators=450, learning_rate=0.025, num_leaves=9,
            max_depth=4, min_child_samples=35, subsample=0.85,
            colsample_bytree=0.75, reg_lambda=10.0, reg_alpha=0.2,
            random_state=seed, n_jobs=-1, verbosity=-1,
        )
    elif candidate.kind == "hist":
        model = HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=350, max_leaf_nodes=9,
            max_depth=4, min_samples_leaf=30, l2_regularization=8.0,
            random_state=seed,
        )
    elif candidate.kind == "extra":
        model = ExtraTreesClassifier(
            n_estimators=800, min_samples_leaf=8, max_features=0.65,
            class_weight=None, random_state=seed, n_jobs=-1,
        )
    elif candidate.kind == "ebm":
        model = ExplainableBoostingClassifier(
            interactions=5, max_bins=32, learning_rate=0.025,
            max_rounds=450, outer_bags=8, min_samples_leaf=5,
            random_state=seed, n_jobs=-1,
        )
    elif candidate.kind == "tabpfn":
        os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str((CACHE_DIR := ROOT / "cache/tabpfn").resolve()))
        os.environ.setdefault("TABPFN_MODEL_VERSION", "v2")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        from tabpfn import TabPFNClassifier
        model = TabPFNClassifier(
            n_estimators=1,
            device="cpu",
            fit_mode="low_memory",
            random_state=seed,
            show_progress_bar=False,
        )
    elif candidate.kind == "stage_moe":
        maturity = columns.index("log_total_cases")
        return StageMixtureLogistic(maturity, seed).fit(X, y)
    elif candidate.kind == "continuation_cat":
        return CatBoostContinuation(seed).fit(X, y)
    else:
        raise ValueError(candidate.kind)
    model.fit(X, y)
    return model


def source_screen(source: pd.DataFrame, sets: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    y = source["state"].to_numpy(int)
    prediction_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(CANDIDATES):
        columns = sets[candidate.feature_set]
        X = source[columns].to_numpy(float)
        sums = np.zeros((len(source), STATES), dtype=float)
        counts = np.zeros(len(source), dtype=int)
        for repeat in range(REPEATS):
            splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
            for fold, (fit_index, test_index) in enumerate(splitter.split(X, y)):
                model = fit_model(
                    candidate, columns, X[fit_index], y[fit_index],
                    SEED + candidate_index * 1000 + repeat * 10 + fold,
                )
                probability = ensure_probability(model.predict_proba(X[test_index]))
                sums[test_index] += probability
                counts[test_index] += 1
                fold_rows.append(
                    {
                        "model": candidate.name,
                        "repeat": repeat,
                        "fold": fold,
                        **metrics(y[test_index], probability),
                    }
                )
        if not np.all(counts == REPEATS):
            raise RuntimeError(f"OOF coverage failure for {candidate.name}")
        probability = sums / counts[:, None]
        values = metrics(y, probability)
        model_folds = [row for row in fold_rows if row["model"] == candidate.name]
        values.update(
            {
                "model": candidate.name,
                "kind": candidate.kind,
                "feature_set": candidate.feature_set,
                "feature_count": len(columns),
                "fold_rps_sd": float(np.std([row["ranked_probability_score"] for row in model_folds], ddof=1)),
                "fold_rps_worst": float(max(row["ranked_probability_score"] for row in model_folds)),
            }
        )
        summary_rows.append(values)
        block = pd.DataFrame(
            {
                "analysis_active_moiety_id": source["analysis_active_moiety_id"],
                "state": y,
                "model": candidate.name,
                "probability_state_0": probability[:, 0],
                "probability_state_1": probability[:, 1],
                "probability_state_2": probability[:, 2],
            }
        )
        prediction_rows.append(block)
        print(
            f"{candidate.name}: RPS={values['ranked_probability_score']:.6f} "
            f"logloss={values['ordinal_log_loss']:.6f} anyAUC={values['any_auc']:.4f}",
            flush=True,
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["ranked_probability_score", "ordinal_log_loss", "fold_rps_sd", "feature_count", "model"]
    ).reset_index(drop=True)
    summary["source_rank"] = np.arange(1, len(summary) + 1)
    winner_name = str(summary.iloc[0]["model"])
    winner = next(candidate for candidate in CANDIDATES if candidate.name == winner_name)
    report = {
        "selection_rule": "minimum repeated source OOF RPS; ties by log loss, fold SD, feature count",
        "winner": winner_name,
        "winner_candidate": winner.__dict__,
        "repeats": REPEATS,
        "folds": FOLDS,
        "target_labels_read": False,
    }
    return pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(fold_rows), report


def fit_temperature(y: np.ndarray, probability: np.ndarray) -> float:
    logits = np.log(ensure_probability(probability))
    result = minimize_scalar(
        lambda log_t: log_loss(y, softmax(logits / math.exp(log_t), axis=1), labels=[0, 1, 2]),
        bounds=(-2.5, 2.5), method="bounded",
    )
    return float(math.exp(result.x))


def apply_temperature(probability: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.log(ensure_probability(probability)) / temperature, axis=1)


def label_shift_em(
    probability: np.ndarray,
    source_prior: np.ndarray,
    shrinkage: float = 50.0,
    max_iter: int = 1000,
) -> tuple[np.ndarray, dict[str, Any]]:
    source_prior = np.clip(np.asarray(source_prior, float), 1e-8, None)
    source_prior /= source_prior.sum()
    target_prior = source_prior.copy()
    converged = False
    for iteration in range(max_iter):
        weight = target_prior / source_prior
        adjusted = ensure_probability(probability * weight[None, :])
        empirical = adjusted.mean(axis=0)
        updated = (len(probability) * empirical + shrinkage * source_prior) / (len(probability) + shrinkage)
        if np.max(np.abs(updated - target_prior)) < 1e-10:
            target_prior = updated
            converged = True
            break
        target_prior = updated
    final = ensure_probability(probability * (target_prior / source_prior)[None, :])
    return final, {
        "method": "source-calibrated EM prior shift with source-prior shrinkage",
        "source_prior": source_prior.tolist(),
        "estimated_target_prior": target_prior.tolist(),
        "shrinkage_equivalent_n": shrinkage,
        "iterations": iteration + 1,
        "converged": converged,
    }


def paired_source_bootstrap(
    y: np.ndarray, winner: np.ndarray, comparator: np.ndarray, replicates: int = BOOTSTRAPS
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 991)
    differences = []
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y))
        differences.append(
            metrics(y[index], comparator[index])["ranked_probability_score"]
            - metrics(y[index], winner[index])["ranked_probability_score"]
        )
    return {
        "positive_means_winner_lower_rps": True,
        "mean_delta": float(np.mean(differences)),
        "ci95": [float(value) for value in np.quantile(differences, [0.025, 0.975])],
        "probability_delta_positive": float(np.mean(np.asarray(differences) > 0)),
    }


def screen() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sets = feature_sets(manifest["blocks"])
    source_columns = ["analysis_active_moiety_id", "state", *sets["full"]]
    source = pd.read_parquet(SOURCE_PATH, columns=source_columns)
    predictions, fold_metrics, report = source_screen(source, sets)
    summary = (
        predictions.groupby("model", sort=False)
        .apply(lambda frame: pd.Series(metrics(
            frame["state"].to_numpy(int),
            frame[["probability_state_0", "probability_state_1", "probability_state_2"]].to_numpy(float),
        )), include_groups=False)
        .reset_index()
    )
    candidate_meta = pd.DataFrame([candidate.__dict__ for candidate in CANDIDATES])
    summary = summary.merge(candidate_meta, left_on="model", right_on="name").drop(columns="name")
    stability = fold_metrics.groupby("model")["ranked_probability_score"].agg(["std", "max"]).reset_index()
    summary = summary.merge(stability, on="model").rename(columns={"std": "fold_rps_sd", "max": "fold_rps_worst"})
    summary["feature_count"] = summary["feature_set"].map(lambda value: len(sets[value]))
    summary = summary.sort_values(["ranked_probability_score", "ordinal_log_loss", "fold_rps_sd", "feature_count", "model"]).reset_index(drop=True)
    summary["source_rank"] = np.arange(1, len(summary) + 1)
    winner_name = str(summary.iloc[0]["model"])
    report["winner"] = winner_name
    report["source_metrics"] = summary.to_dict(orient="records")
    winner_oof = predictions.loc[predictions["model"].eq(winner_name)].sort_values("analysis_active_moiety_id")
    y = winner_oof["state"].to_numpy(int)
    oof_probability = winner_oof[["probability_state_0", "probability_state_1", "probability_state_2"]].to_numpy(float)
    temperature = fit_temperature(y, oof_probability)
    calibrated_oof = apply_temperature(oof_probability, temperature)
    report["temperature"] = temperature
    report["winner_oof_raw"] = metrics(y, oof_probability)
    report["winner_oof_temperature"] = metrics(y, calibrated_oof)
    comparisons = {}
    for comparator_name in ["legacy_rate_then_count", "multinomial_core", "univariate_count_multinomial"]:
        comparator = predictions.loc[predictions["model"].eq(comparator_name)].sort_values("analysis_active_moiety_id")
        comparisons[comparator_name] = paired_source_bootstrap(
            y, oof_probability,
            comparator[["probability_state_0", "probability_state_1", "probability_state_2"]].to_numpy(float),
        )
    report["paired_source_bootstrap"] = comparisons

    winner_candidate = next(candidate for candidate in CANDIDATES if candidate.name == winner_name)
    columns = sets[winner_candidate.feature_set]
    X_source = source[columns].to_numpy(float)
    # Target labels are deliberately not projected from the parquet file here.
    target = pd.read_parquet(TARGET_PATH, columns=["analysis_active_moiety_id", *columns])
    X_target = target[columns].to_numpy(float)
    ensemble = []
    models = []
    for seed_offset in range(5):
        model = fit_model(winner_candidate, columns, X_source, y, SEED + 50_000 + seed_offset)
        models.append(model)
        ensemble.append(ensure_probability(model.predict_proba(X_target)))
    raw_target = ensure_probability(np.mean(ensemble, axis=0))
    temperature_target = apply_temperature(raw_target, temperature)
    source_prior = np.bincount(y, minlength=3).astype(float) / len(y)
    shifted_target, shift_report = label_shift_em(temperature_target, source_prior)
    report["label_shift"] = shift_report
    output = pd.DataFrame({"analysis_active_moiety_id": target["analysis_active_moiety_id"]})
    for label, probability in [
        ("raw", raw_target), ("temperature", temperature_target), ("label_shift", shifted_target)
    ]:
        for state in range(3):
            output[f"{label}_probability_state_{state}"] = probability[:, state]
    atomic_parquet(output, OUTPUT / "target_label_blind_predictions.parquet")
    atomic_parquet(predictions, OUTPUT / "source_repeated_oof_predictions.parquet")
    atomic_parquet(fold_metrics, OUTPUT / "source_fold_metrics.parquet")
    summary.to_csv(OUTPUT / "source_model_ranking.csv", index=False, encoding="utf-8-sig")
    artifact = {
        "winner_name": winner_name,
        "candidate": winner_candidate,
        "feature_columns": columns,
        "models": models,
        "temperature": temperature,
        "source_prior": source_prior,
        "label_shift": shift_report,
    }
    joblib.dump(artifact, OUTPUT / "source_selected_model.joblib", compress=3)
    report.update(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_rows": len(source),
            "target_rows_scored_without_labels": len(target),
            "winner_feature_columns": columns,
            "target_labels_read": False,
            "target_prediction_file_contains_labels": False,
        }
    )
    atomic_json(report, OUTPUT / "source_model_selection_report.json")
    print(json.dumps({
        "winner": winner_name,
        "winner_oof_raw": report["winner_oof_raw"],
        "winner_oof_temperature": report["winner_oof_temperature"],
        "label_shift": shift_report,
        "target_labels_read": False,
    }, ensure_ascii=False, indent=2), flush=True)


def target_intercept_crossfit(y: np.ndarray, probability: np.ndarray) -> np.ndarray:
    logits = np.log(ensure_probability(probability))
    result = np.zeros_like(probability)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 800)
    for fit_index, test_index in splitter.split(logits, y):
        def objective(value: np.ndarray) -> float:
            intercept = np.array([value[0], value[1], 0.0])
            return float(log_loss(y[fit_index], softmax(logits[fit_index] + intercept, axis=1), labels=[0, 1, 2]))
        fitted = minimize(objective, np.zeros(2), method="BFGS")
        intercept = np.array([fitted.x[0], fitted.x[1], 0.0])
        result[test_index] = softmax(logits[test_index] + intercept, axis=1)
    return ensure_probability(result)


def ranking_utility(frame: pd.DataFrame, score_columns: dict[str, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    y = frame["state"].to_numpy(int)
    positives = int((y == 2).sum())
    rows: list[dict[str, Any]] = []
    for name, column in score_columns.items():
        ordered = frame.sort_values(column, ascending=False).reset_index(drop=True)
        for k in (10, 20, 40):
            selected = ordered.head(k)
            hits = int((selected["state"] == 2).sum())
            rows.append({
                "method": name, "k": k, "hits": hits,
                "precision_at_k": hits / k,
                "recall_at_k": hits / max(positives, 1),
                "reviews_per_high_concern_hit": k / max(hits, 1),
                "work_reduction_vs_review_all": 1.0 - k / len(frame),
            })
    recall = {}
    target_hits = math.ceil(0.5 * positives)
    for name, column in score_columns.items():
        ordered = frame.sort_values(column, ascending=False).reset_index(drop=True)
        cumulative = ordered["state"].eq(2).cumsum().to_numpy()
        needed = int(np.flatnonzero(cumulative >= target_hits)[0] + 1)
        recall[name] = {
            "reviews_for_at_least_50pct_recall": needed,
            "work_reduction_vs_review_all": 1.0 - needed / len(frame),
            "reviews_per_high_concern_hit": needed / target_hits,
        }
    return pd.DataFrame(rows), recall


def evaluate() -> None:
    checkpoint = json.loads((OUTPUT / "source_model_selection_report.json").read_text(encoding="utf-8"))
    if checkpoint.get("target_labels_read") is not False:
        raise RuntimeError("Missing valid label-blind checkpoint")
    prediction = pd.read_parquet(OUTPUT / "target_label_blind_predictions.parquet")
    target = pd.read_parquet(
        TARGET_PATH,
        columns=[
            "analysis_active_moiety_id", "state", "log_observed_dili",
            "raw_dili_log_rate", "log_ror_haldane", "log_prr_haldane", "ic025",
        ],
    )
    frame = target.merge(prediction, on="analysis_active_moiety_id", validate="one_to_one")
    y = frame["state"].to_numpy(int)
    probabilities = {}
    for label in ("raw", "temperature", "label_shift"):
        probabilities[label] = frame[[f"{label}_probability_state_{state}" for state in range(3)]].to_numpy(float)
    crossfit = target_intercept_crossfit(y, probabilities["raw"])
    for state in range(3):
        frame[f"target_crossfit_probability_state_{state}"] = crossfit[:, state]
    evaluation = {label: metrics(y, value) for label, value in probabilities.items()}
    evaluation["target_crossfit_intercept_secondary"] = metrics(y, crossfit)
    score_columns = {
        "selected_model_raw": "raw_probability_state_2",
        "selected_model_label_shift": "label_shift_probability_state_2",
        "dili_count": "log_observed_dili",
        "dili_rate": "raw_dili_log_rate",
        "ror": "log_ror_haldane",
        "prr": "log_prr_haldane",
        "ic025": "ic025",
    }
    utility, recall = ranking_utility(frame, score_columns)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "winner_selected_source_only": checkpoint["winner"],
        "target_n": len(frame),
        "target_state_counts": {str(k): int(v) for k, v in frame["state"].value_counts().sort_index().items()},
        "target_metrics": evaluation,
        "predicted_class_proportions": {
            label: probabilities[label].mean(axis=0).tolist() for label in probabilities
        },
        "observed_class_proportions": (np.bincount(y, minlength=3) / len(y)).tolist(),
        "ranking_50pct_recall": recall,
        "target_crossfit_intercept_is_secondary_not_deployable": True,
    }
    atomic_parquet(frame, OUTPUT / "target_evaluated_predictions.parquet")
    utility.to_csv(OUTPUT / "target_ranking_utility.csv", index=False, encoding="utf-8-sig")
    atomic_json(result, OUTPUT / "target_evaluation_report.json")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def smoke() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sets = feature_sets(manifest["blocks"])
    source = pd.read_parquet(SOURCE_PATH, columns=["state", *sets["full"]])
    train_index, test_index = train_test_split(
        np.arange(len(source)), test_size=0.2, stratify=source["state"], random_state=SEED
    )
    y = source["state"].to_numpy(int)
    for index, candidate in enumerate(CANDIDATES):
        columns = sets[candidate.feature_set]
        X = source[columns].to_numpy(float)
        model = fit_model(candidate, columns, X[train_index], y[train_index], SEED + index)
        probability = ensure_probability(model.predict_proba(X[test_index]))
        if probability.shape != (len(test_index), 3):
            raise RuntimeError(f"Invalid probability shape for {candidate.name}: {probability.shape}")
        print(candidate.name, metrics(y[test_index], probability)["ranked_probability_score"], flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "screen", "evaluate"])
    args = parser.parse_args()
    if args.mode == "smoke":
        smoke()
    elif args.mode == "screen":
        screen()
    else:
        evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
