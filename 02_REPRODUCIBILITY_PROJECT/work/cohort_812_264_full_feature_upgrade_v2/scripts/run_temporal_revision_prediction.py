#!/usr/bin/env python
"""Predict later DILIrank upward revisions from strictly earlier FAERS history."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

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
ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
SEED = 20260826
REPEATS = 5
FOLDS = 5
BOOTSTRAPS = 2000
CUTOFFS = ["2007Q4", "2009Q4", "2011Q4", "2013Q4", "2015Q4"]


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def ece(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        selected = (probability >= left) & (probability < right if right < 1 else probability <= right)
        if selected.any():
            result += selected.mean() * abs(y[selected].mean() - probability[selected].mean())
    return float(result)


def binary_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "ece": ece(y, probability),
    }


def slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values.astype(float), 1)[0])


def window(values: np.ndarray, size: int) -> np.ndarray:
    return values[-size:] if len(values) >= size else values


def history_features(group: pd.DataFrame, cutoff_index: int) -> dict[str, float]:
    history = group.loc[group["quarter_index"].le(cutoff_index)].sort_values("quarter_index")
    total = history["version_total_ps_cases"].to_numpy(float)
    dili = history["version_dili_ps_cases"].to_numpy(float)
    cumulative_total = float(total.sum())
    cumulative_dili = float(dili.sum())
    smoothed_rate = (cumulative_dili + 0.5) / (cumulative_total + 1.0)
    result = {
        "log_total": math.log1p(cumulative_total),
        "log_dili": math.log1p(cumulative_dili),
        "logit_rate": math.log(smoothed_rate / (1 - smoothed_rate)),
        "active_quarters": float(np.sum(total > 0)),
        "dili_active_fraction": float(np.mean(dili > 0)) if len(dili) else 0.0,
        "max_quarterly_total": float(np.max(total)) if len(total) else 0.0,
        "max_quarterly_dili": float(np.max(dili)) if len(dili) else 0.0,
        "total_slope_12": slope(np.log1p(window(total, 12))),
        "dili_slope_12": slope(np.log1p(window(dili, 12))),
    }
    for size in (4, 8, 12):
        recent_total = float(window(total, size).sum())
        recent_dili = float(window(dili, size).sum())
        recent_rate = (recent_dili + 0.5) / (recent_total + 1.0)
        result[f"recent_{size}_log_total"] = math.log1p(recent_total)
        result[f"recent_{size}_log_dili"] = math.log1p(recent_dili)
        result[f"recent_{size}_logit_rate"] = math.log(recent_rate / (1 - recent_rate))
        result[f"recent_{size}_active_fraction"] = float(np.mean(window(total, size) > 0)) if len(total) else 0.0
    recent_total = float(window(total, 8).sum())
    recent_dili = float(window(dili, 8).sum())
    previous_total = float(total[-16:-8].sum()) if len(total) > 8 else 0.0
    previous_dili = float(dili[-16:-8].sum()) if len(dili) > 8 else 0.0
    result["total_growth_8"] = math.log1p(recent_total) - math.log1p(previous_total)
    result["dili_growth_8"] = math.log1p(recent_dili) - math.log1p(previous_dili)
    positive_total = np.flatnonzero(total > 0)
    positive_dili = np.flatnonzero(dili > 0)
    result["quarters_since_first_report"] = float(len(total) - 1 - positive_total[0]) if len(positive_total) else 0.0
    result["quarters_since_last_dili"] = float(len(total) - 1 - positive_dili[-1]) if len(positive_dili) else float(len(total))
    return result


def build_endpoint() -> pd.DataFrame:
    source = pd.read_parquet(
        OUTPUT / "source_feature_matrix.parquet",
        columns=["analysis_active_moiety_id", "ltkb_ids"],
    )
    temporal = pd.read_parquet(
        PROJECT / "data/processed/dilirank_temporal_benchmark.parquet",
        columns=["ltkb_id", "label_v1", "label_v2", "label_revision_eligible", "upward_revision"],
    )
    exploded = source.assign(ltkb_id=source["ltkb_ids"].fillna("").str.split("|")).explode("ltkb_id")
    merged = exploded.merge(temporal, on="ltkb_id", how="left", validate="many_to_one")
    records = []
    for identity, group in merged.groupby("analysis_active_moiety_id", sort=False):
        eligible = group["label_revision_eligible"].fillna(False).astype(bool)
        if not eligible.any():
            continue
        old_labels = sorted(set(group.loc[eligible, "label_v1"].dropna().astype(str)))
        events = sorted(set(group.loc[eligible, "upward_revision"].dropna().astype(bool)))
        if len(old_labels) != 1 or len(events) != 1:
            raise RuntimeError(f"Conflicting temporal endpoint for {identity}")
        records.append({
            "analysis_active_moiety_id": identity,
            "label_v1": old_labels[0],
            "old_ambiguous": int(old_labels[0] == "ambiguous-dili-concern"),
            "upward_revision": int(events[0]),
        })
    endpoint = pd.DataFrame(records)
    if len(endpoint) != 430 or int(endpoint["upward_revision"].sum()) != 46:
        raise RuntimeError("Unexpected temporal endpoint size")
    return endpoint


def make_model(name: str, seed: int):
    if name == "dynamic_catboost":
        return CatBoostClassifier(
            iterations=350,
            depth=3,
            learning_rate=0.03,
            l2_leaf_reg=10,
            random_seed=seed,
            loss_function="Logloss",
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.3, max_iter=5000, random_state=seed)),
    ])


def evaluate_cutoff(data: pd.DataFrame, feature_sets: dict[str, list[str]], cutoff: str):
    y = data["upward_revision"].to_numpy(int)
    prediction_frames = []
    metric_rows = []
    for model_index, (name, columns) in enumerate(feature_sets.items()):
        X = data[columns].to_numpy(float)
        summed = np.zeros(len(data), dtype=float)
        counts = np.zeros(len(data), dtype=int)
        fold_values = []
        for repeat in range(REPEATS):
            splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
            for fold, (fit_index, test_index) in enumerate(splitter.split(X, y)):
                model = make_model(name, SEED + model_index * 1000 + repeat * 10 + fold)
                model.fit(X[fit_index], y[fit_index])
                probability = model.predict_proba(X[test_index])[:, 1]
                summed[test_index] += probability
                counts[test_index] += 1
                fold_values.append(binary_metrics(y[test_index], probability))
        probability = summed / counts
        values = binary_metrics(y, probability)
        values.update({
            "cutoff": cutoff,
            "model": name,
            "feature_count": len(columns),
            "fold_auc_sd": float(np.std([item["roc_auc"] for item in fold_values], ddof=1)),
            "fold_brier_sd": float(np.std([item["brier_score"] for item in fold_values], ddof=1)),
        })
        metric_rows.append(values)
        prediction_frames.append(pd.DataFrame({
            "analysis_active_moiety_id": data["analysis_active_moiety_id"],
            "label_v1": data["label_v1"],
            "upward_revision": y,
            "cutoff": cutoff,
            "model": name,
            "probability": probability,
        }))
    return pd.DataFrame(metric_rows), pd.concat(prediction_frames, ignore_index=True)


def bootstrap_comparison(predictions: pd.DataFrame) -> dict[str, dict[str, float]]:
    data = predictions.loc[predictions["cutoff"].eq("2015Q4")]
    pivot = data.pivot(index="analysis_active_moiety_id", columns="model", values="probability")
    y = data.drop_duplicates("analysis_active_moiety_id").set_index("analysis_active_moiety_id").loc[pivot.index, "upward_revision"].to_numpy(int)
    groups = [np.flatnonzero(y == value) for value in (0, 1)]
    rng = np.random.default_rng(SEED + 993)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        cat = binary_metrics(y[index], pivot["dynamic_catboost"].to_numpy()[index])
        count = binary_metrics(y[index], pivot["count_logistic"].to_numpy()[index])
        dynamic_logistic = binary_metrics(y[index], pivot["dynamic_logistic"].to_numpy()[index])
        draws["catboost_minus_count_auc"].append(cat["roc_auc"] - count["roc_auc"])
        draws["count_minus_catboost_brier"].append(count["brier_score"] - cat["brier_score"])
        draws["catboost_minus_dynamic_logistic_auc"].append(cat["roc_auc"] - dynamic_logistic["roc_auc"])
        draws["dynamic_logistic_minus_catboost_brier"].append(dynamic_logistic["brier_score"] - cat["brier_score"])
    return {
        name: {
            "mean": float(np.mean(values)),
            "ci95": [float(value) for value in np.quantile(values, [0.025, 0.975])],
            "probability_positive": float(np.mean(np.asarray(values) > 0)),
        }
        for name, values in draws.items()
    }


def top_k(predictions: pd.DataFrame) -> list[dict]:
    rows = []
    for (cutoff, model), group in predictions.groupby(["cutoff", "model"]):
        ordered = group.sort_values(["probability", "analysis_active_moiety_id"], ascending=[False, True])
        for k in (10, 20, 40):
            selected = ordered.head(k)
            rows.append({
                "cutoff": cutoff,
                "model": model,
                "k": k,
                "revision_hits": int(selected["upward_revision"].sum()),
                "precision": float(selected["upward_revision"].mean()),
                "recall": float(selected["upward_revision"].sum() / group["upward_revision"].sum()),
            })
    return rows


def main() -> int:
    endpoint = build_endpoint()
    panel = pd.read_parquet(OUTPUT / "source_strict_snapshot_quarter_panel.parquet")
    quarter_index = panel.drop_duplicates("quarter").set_index("quarter")["quarter_index"].to_dict()
    groups = {identity: group for identity, group in panel.groupby("analysis_active_moiety_id", sort=False)}
    data_by_cutoff = []
    all_metrics = []
    all_predictions = []
    dynamic_columns = None
    for cutoff in CUTOFFS:
        rows = []
        for row in endpoint.itertuples(index=False):
            values = history_features(groups[row.analysis_active_moiety_id], int(quarter_index[cutoff]))
            rows.append({
                "analysis_active_moiety_id": row.analysis_active_moiety_id,
                "label_v1": row.label_v1,
                "old_ambiguous": row.old_ambiguous,
                "upward_revision": row.upward_revision,
                "cutoff": cutoff,
                **values,
            })
        data = pd.DataFrame(rows)
        if dynamic_columns is None:
            dynamic_columns = [column for column in data.columns if column not in {
                "analysis_active_moiety_id", "label_v1", "upward_revision", "cutoff"
            }]
        feature_sets = {
            "starting_label_only": ["old_ambiguous"],
            "count_logistic": ["old_ambiguous", "log_dili", "log_total"],
            "rate_logistic": ["old_ambiguous", "logit_rate", "log_total"],
            "count_rate_logistic": ["old_ambiguous", "log_dili", "logit_rate", "log_total"],
            "dynamic_logistic": dynamic_columns,
            "dynamic_catboost": dynamic_columns,
        }
        metrics_frame, prediction_frame = evaluate_cutoff(data, feature_sets, cutoff)
        data_by_cutoff.append(data)
        all_metrics.append(metrics_frame)
        all_predictions.append(prediction_frame)
        best = metrics_frame.sort_values(["brier_score", "log_loss"]).iloc[0]
        print(f"{cutoff}: best={best['model']} AUC={best['roc_auc']:.4f} Brier={best['brier_score']:.4f}", flush=True)
    feature_frame = pd.concat(data_by_cutoff, ignore_index=True)
    metric_frame = pd.concat(all_metrics, ignore_index=True)
    prediction_frame = pd.concat(all_predictions, ignore_index=True)
    feature_frame.to_parquet(OUTPUT / "temporal_revision_features.parquet", index=False)
    metric_frame.to_csv(OUTPUT / "temporal_revision_metrics.csv", index=False, encoding="utf-8-sig")
    prediction_frame.to_parquet(OUTPUT / "temporal_revision_oof_predictions.parquet", index=False)
    utility = pd.DataFrame(top_k(prediction_frame))
    utility.to_csv(OUTPUT / "temporal_revision_topk.csv", index=False, encoding="utf-8-sig")
    report = {
        "analysis_id": "strict_pre2016_faers_prediction_of_later_dilirank_revision",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_n": len(endpoint),
        "upward_revisions": int(endpoint["upward_revision"].sum()),
        "stable_comparators": int((1 - endpoint["upward_revision"]).sum()),
        "old_label_counts": {str(key): int(value) for key, value in endpoint["label_v1"].value_counts().items()},
        "cutoffs": CUTOFFS,
        "report_history_semantics": "selected-report-version arrival quarter; no report version arriving after each cutoff is used",
        "modeling": "five repeats of five-fold stratified out-of-fold prediction; no oversampling",
        "metrics": metric_frame.to_dict(orient="records"),
        "paired_2015_bootstrap": bootstrap_comparison(prediction_frame),
        "top_k": utility.to_dict(orient="records"),
        "temporal_claim": "FAERS predictors end at or before 2015Q4; the later DILIrank 2.0 revision outcome was published in 2025.",
        "boundary": "This predicts later knowledge-category revision, not the biological onset date of liver injury or a dated regulatory decision.",
    }
    atomic_json(report, OUTPUT / "temporal_revision_report.json")
    print(json.dumps({
        "cohort_n": report["cohort_n"],
        "upward_revisions": report["upward_revisions"],
        "metrics_2015": metric_frame.loc[metric_frame["cutoff"].eq("2015Q4")].to_dict(orient="records"),
        "paired_2015_bootstrap": report["paired_2015_bootstrap"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
