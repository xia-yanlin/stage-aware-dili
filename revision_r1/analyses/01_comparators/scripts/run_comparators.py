"""WP1 comparator evaluation using the frozen JTM cohort outputs."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "01_comparators"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")
FROZEN_DATA = REPO_ROOT / "data/modeling_outputs"


import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.special import xlogy
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


ROOT = MODULE
OUT = RESULTS
SPEC = json.loads((CONFIG).read_text(encoding="utf-8-sig"))
FROZEN = FROZEN_DATA
ID = SPEC["identity_column"]
STATE = SPEC["outcome_column"]
P_COLS = [f"probability_state_{state}" for state in range(3)]
TOP_K = tuple(SPEC["metrics"]["ranking_k"])
BOOTSTRAP = SPEC["bootstrap"]


@dataclass(frozen=True)
class Prediction:
    ranking_score: np.ndarray
    probabilities: np.ndarray | None = None


def frozen_parquet(name, columns=None):
    return pd.read_parquet(FROZEN / f"{name}.parquet", columns=columns)


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def align_to_ids(frame, ids):
    indexed = frame.set_index(ID)
    require(indexed.index.is_unique, "Duplicate frozen input identities")
    require(set(indexed.index) == set(ids), "Frozen input identities do not match")
    return indexed.loc[ids]


def verify_cohort(ids, y, cohort):
    expected = SPEC["expected_cohorts"][cohort]
    require(pd.Index(ids).is_unique, f"Duplicate {cohort} identities")
    require(
        len(y) == expected["n"]
        and np.bincount(y, minlength=3).tolist() == expected["state_counts"],
        f"Frozen {cohort} state counts do not match",
    )


def checked_probability(values):
    require(
        np.isfinite(values).all()
        and ((values >= 0) & (values <= 1)).all()
        and np.allclose(values.sum(axis=1), 1, atol=1e-10, rtol=0),
        "Invalid probability matrix",
    )
    return values


def rps_losses(y, p):
    return np.square(np.cumsum(p, axis=1)[:, :2] - (y[:, None] <= np.arange(2))).mean(axis=1)


def review_order(ids, score):
    require(np.isfinite(score).all(), "Nonfinite ranking score")
    return np.lexsort((ids.astype(str), -score))


def review_metrics(y, ids, score, weights):
    order = review_order(ids, score)
    hits = y[order] == 2
    ordered_weights = weights[:, order]
    ranks = ordered_weights.cumsum(axis=1)
    total_hits = int(hits.sum())
    needed = (total_hits + 1) // 2
    result = {}
    previous_ranks = ranks - ordered_weights
    for k in TOP_K:
        # Cap each block of duplicate sampled identities at the review budget.
        previous_ranks = ranks - ordered_weights
        retained = np.minimum(ordered_weights, np.maximum(k - previous_ranks, 0))
        result[f"hits_at_{k}"] = retained[:, hits].sum(axis=1)
        result[f"precision_at_{k}"] = result[f"hits_at_{k}"] / k
        result[f"recall_at_{k}"] = result[f"hits_at_{k}"] / total_hits
    hit_weights = ordered_weights[:, hits]
    hit_ranks = ranks[:, hits]
    cumulative_hits = hit_weights.cumsum(axis=1)
    first = np.argmax(cumulative_hits >= needed, axis=1)
    rows = np.arange(len(weights))
    result["k50"] = hit_ranks[rows, first] - (cumulative_hits[rows, first] - needed)
    return result


def locked_target():
    target = frozen_parquet(
        "target_evaluated_predictions",
        [ID, STATE, "log_observed_dili", "ic025", *[f"raw_{col}" for col in P_COLS]],
    )
    ids = target[ID].to_numpy(str)
    y = target[STATE].to_numpy(int)
    verify_cohort(ids, y, "target")
    p = checked_probability(target[[f"raw_{col}" for col in P_COLS]].to_numpy(float))
    predictions = {"final": Prediction(p[:, 2], p)}
    univariate = frozen_parquet("pv_univariate_target_predictions")
    for model in SPEC["comparators"]:
        if model["kind"] == "frozen_univariate":
            (feature,) = model["features"]
            block = align_to_ids(univariate.loc[univariate["feature"].eq(feature)], ids)
            require(np.array_equal(block[STATE].to_numpy(int), y), "Frozen target labels disagree")
            univariate_p = checked_probability(block[P_COLS].to_numpy(float))
            predictions[model["id"]] = Prediction(target[feature].to_numpy(float), univariate_p)
    return ids, y, predictions


def write_json(filename, record):
    path = OUT / filename
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_target_baseline(ids, y, predictions):
    settings = SPEC["baseline_check"]
    record = {
        "pass": True,
        "target_n": len(y),
        "target_state_counts": np.bincount(y, minlength=3).tolist(),
        "absolute_rps_tolerance": settings["absolute_rps_tolerance"],
        "target_checks": {},
        "analysis_settings": {
            "cv_repeats": SPEC["cross_validation"]["repeats"],
            "cv_folds": SPEC["cross_validation"]["folds"],
            "ece_bins": SPEC["metrics"]["ece"]["bins"],
            "ranking_k": TOP_K,
            "bootstrap": BOOTSTRAP,
            "development_bootstrap": SPEC["development_bootstrap"],
            "holm_family_size": SPEC["paired_comparisons"]["holm_family_size"],
            "phenotype_feature_count": len(next(
                model["features"] for model in SPEC["comparators"] if model["id"] == "multinomial_phenotype"
            )),
        },
    }
    for model, expected in settings["expected_target"].items():
        prediction = predictions[model]
        observed = {"rps": float(rps_losses(y, prediction.probabilities).mean())}
        rank_metrics = review_metrics(y, ids, prediction.ranking_score, np.ones((1, len(y)), dtype=int))
        for metric in [*[f"hits_at_{k}" for k in TOP_K], "k50"]:
            observed[metric] = int(rank_metrics[metric][0])
        passed = all(
            abs(observed[key] - value) <= record["absolute_rps_tolerance"]
            if key == "rps" else observed[key] == value
            for key, value in expected.items()
        )
        record["pass"] &= passed
        record["target_checks"][model] = {"expected": expected, "observed": observed, "pass": passed}
    write_json("reproduction_checks.json", record)
    require(record["pass"], "Frozen target baseline did not reproduce; see outputs/reproduction_checks.json")
    return record



def read_model_features(frame):
    # Fractions use the same hepatic-report denominator in the frozen context.
    us, known = frame[["us_fraction_dili", "country_known_fraction_dili"]].to_numpy(float).T
    require(np.all((us >= 0) & (us <= known) & (known <= 1)), "Invalid geographic fractions")
    share = np.divide(us, known, out=np.zeros_like(us), where=known > 0)
    frame["us_non_us_entropy_dili"] = -(xlogy(share, share) + xlogy(1 - share, 1 - share))
    return frame


def normalize_probability(p):
    clipped = p.clip(SPEC["fitting"]["clipping_floor"], 1)
    return clipped / clipped.sum(axis=1, keepdims=True)


def scaled_logistic(x, y, test, strength, seed):
    settings = SPEC["fitting"]["logistic"]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=strength, solver=settings["solver"], l1_ratio=settings["l1_ratio"],
            fit_intercept=settings["fit_intercept"], max_iter=settings["max_iter"],
            random_state=seed,
        ),
    )
    return model.fit(x, y).predict_proba(test)


def fit_predict(model, x, y, test, seed):
    kind = model["kind"]
    strength = model["C"]
    concerned = y >= 1
    if kind == "equal_weight":
        return StandardScaler().fit(x).transform(test).sum(axis=1)
    if kind == "conditional_score":
        return scaled_logistic(x[concerned], y[concerned] == 2, test, strength, seed)[:, 1]
    if kind == "continuation":
        any_score = scaled_logistic(x[:, [0]], concerned, test[:, [0]], strength, seed)[:, 1]
        conditional = scaled_logistic(
            x[concerned, 1:2], y[concerned] == 2, test[:, [1]], strength, seed + 1,
        )[:, 1]
        p = normalize_probability(np.column_stack([
            1 - any_score, any_score * (1 - conditional), any_score * conditional,
        ]))
    else:
        p = scaled_logistic(x, y, test, strength, seed)
    return normalize_probability(p)


def make_prediction(values, source_score=None):
    if values.ndim == 1:
        return Prediction(values)
    probabilities = checked_probability(values)
    score = probabilities[:, 2] if source_score is None else source_score
    return Prediction(score, probabilities)


def fit_comparators(target_ids, target_predictions):
    # Preserve source file order for exact reproduction of the original folds.
    components = SPEC["fitting"]["vigirank_components"]["geographic_spread"]
    features = set().union(*(model["features"] for model in SPEC["comparators"]))
    features.remove(components["column"])
    features.update(components["inputs"])
    source = read_model_features(frozen_parquet("source_feature_matrix", [ID, STATE, *sorted(features)]))
    target = read_model_features(frozen_parquet("target_feature_matrix", [ID, *sorted(features)]))
    ids = source[ID].to_numpy(str)
    y = source[STATE].to_numpy(int)
    verify_cohort(ids, y, "development")
    require(not set(ids).intersection(target_ids), "Development and target identities overlap")
    target = align_to_ids(target, target_ids)
    require(
        np.isfinite(source[sorted(features)].to_numpy(float)).all()
        and np.isfinite(target[sorted(features)].to_numpy(float)).all(),
        "Unexpected missing or nonfinite model features",
    )

    locked_oof = frozen_parquet("source_repeated_oof_predictions")
    final_oof = align_to_ids(locked_oof.loc[locked_oof["model"].eq("catboost_full_d5")], ids)
    require(np.array_equal(final_oof[STATE].to_numpy(int), y), "Frozen development labels disagree")
    source_predictions = {"final": make_prediction(final_oof[P_COLS].to_numpy(float))}
    cv = SPEC["cross_validation"]
    seed = cv["base_seed"]
    splits = [
        list(StratifiedKFold(n_splits=cv["folds"], shuffle=True, random_state=seed + repeat).split(ids, y))
        for repeat in range(cv["repeats"])
    ]
    for model in SPEC["comparators"]:
        name = model["id"]
        cols = model["features"]
        x = source[cols].to_numpy(float)
        repeat_predictions = []
        for repeat, folds in enumerate(splits):
            parts = []
            for fold, (train, held_out) in enumerate(folds):
                fit_seed = seed + model["seed_index"] * 1000 + repeat * 10 + fold
                values = fit_predict(model, x[train], y[train], x[held_out], fit_seed)
                parts.append((held_out, values))
            members = np.concatenate([index for index, _ in parts])
            require(np.array_equal(np.sort(members), np.arange(len(y))), "OOF coverage failure")
            repeat_predictions.append(np.concatenate([value for _, value in parts])[np.argsort(members)])
        oof = np.mean(repeat_predictions, axis=0)
        if model["kind"] == "frozen_univariate":
            source_predictions[name] = make_prediction(oof, x[:, 0])
        else:
            source_predictions[name] = make_prediction(oof)
            full_fit_seed = seed + 50_000 + model["seed_index"]
            test_prediction = fit_predict(model, x, y, target[cols].to_numpy(float), full_fit_seed)
            target_predictions[name] = make_prediction(test_prediction)
    return ids, y, source_predictions


def check_dev_baseline(record, y, predictions):
    settings = SPEC["baseline_check"]
    tolerance = settings["absolute_dev_rps_tolerance"]
    record["development_n"] = len(y)
    record["development_state_counts"] = np.bincount(y, minlength=3).tolist()
    record["absolute_dev_rps_tolerance"] = tolerance
    record["development_rps_checks"] = {}
    for method, expected in settings["expected_development_rps"].items():
        observed = float(rps_losses(y, predictions[method].probabilities).mean())
        passed = abs(observed - expected) <= tolerance
        record["pass"] &= passed
        record["development_rps_checks"][method] = {
            "expected": expected, "observed": observed, "pass": passed,
        }
    write_json("reproduction_checks.json", record)
    require(record["pass"], "Frozen development RPS did not reproduce; see outputs/reproduction_checks.json")


def drug_weights(y, settings=BOOTSTRAP):
    """Observed sample followed by stratified bootstrap multiplicities per drug."""
    rng = np.random.default_rng(settings["seed"])
    replicates = settings["ranking_replicates"]
    weights = np.zeros((replicates + 1, len(y)), dtype=np.int32)
    weights[0] = 1
    for state in range(3):
        stratum = np.flatnonzero(y == state)
        for start in range(1, replicates + 1, 1024):
            end = min(start + 1024, replicates + 1)
            draws = rng.choice(stratum, size=(end - start, len(stratum)), replace=True)
            np.add.at(weights, (np.arange(start, end)[:, None], draws), 1)
    return weights


def binary_discrimination(y, score, weights):
    """Compute tied-score AUROC and average precision for all weighted samples."""
    order = np.argsort(-score, kind="stable")
    groups = np.flatnonzero(np.r_[True, score[order][1:] != score[order][:-1]])
    observed = y[order]
    ordered_weights = weights[:, order]
    positive = np.add.reduceat(ordered_weights * observed, groups, axis=1)
    negative = np.add.reduceat(ordered_weights * ~observed, groups, axis=1)
    tp = positive.cumsum(axis=1)
    fp = negative.cumsum(axis=1)
    n_pos, n_neg = tp[:, -1], fp[:, -1]
    auc = ((tp - positive / 2) * negative).sum(axis=1) / (n_pos * n_neg)
    denom = tp + fp
    precision = np.divide(tp, denom, out=np.zeros(tp.shape, dtype=float), where=denom > 0)
    ap = (precision * positive).sum(axis=1) / n_pos
    return auc, ap


def calibration_error(y, probability, weights):
    bins = SPEC["metrics"]["ece"]["bins"]
    edges = np.linspace(0, 1, bins + 1)
    bin_index = np.searchsorted(edges[1:-1], probability, side="right")
    residual = y.astype(float) - probability
    binned_residuals = residual[:, None] * (bin_index[:, None] == np.arange(bins))
    return np.abs(weights @ binned_residuals).sum(axis=1) / weights.sum(axis=1)


def discrimination_inputs(y, prediction):
    relevant = y >= 1
    p = prediction.probabilities
    if p is None:
        return {"conditional": (y[relevant] == 2, prediction.ranking_score[relevant])}
    any_p = p[:, 1:].sum(axis=1)
    return {
        "any": (relevant, any_p),
        "conditional": (y[relevant] == 2, p[relevant, 2] / any_p[relevant]),
    }


def metric_draws(y, ids, prediction, weights, metric_count=None):
    result = review_metrics(y, ids, prediction.ranking_score, weights)
    weights = weights[:metric_count]
    p = prediction.probabilities
    if p is not None:
        losses = np.column_stack([
            rps_losses(y, p),
            np.square(p - np.eye(3)[y]).sum(axis=1),
            -np.log(np.clip(p[np.arange(len(y)), y], np.finfo(float).eps, 1)),
        ])
        means = (weights @ losses) / weights.sum(axis=1, keepdims=True)
        for metric, draws in zip(("rps", "multiclass_brier", "log_loss"), means.T):
            result[metric] = draws
    for task, (labels, score) in discrimination_inputs(y, prediction).items():
        task_weights = weights if task == "any" else weights[:, y >= 1]
        auc, ap = binary_discrimination(labels, score, task_weights)
        result[f"{task}_auroc"] = auc
        result[f"{task}_auprc"] = ap
        if p is not None:
            result[f"{task}_ece"] = calibration_error(labels, score, task_weights)
    return result


def delong_p(labels, final_score, comparator_score):
    """Paired DeLong test via the positive and negative placement differences."""
    def placements(score):
        pos, neg = score[labels], score[~labels]
        comparison = pos[:, None] - neg
        wins = (comparison > 0) + 0.5 * (comparison == 0)
        return wins

    difference = placements(final_score) - placements(comparator_score)
    pos_influence = difference.mean(axis=1)
    neg_influence = difference.mean(axis=0)
    delta = float(difference.mean())
    variance = (
        pos_influence.var(ddof=1) / len(pos_influence)
        + neg_influence.var(ddof=1) / len(neg_influence)
    )
    if variance == 0:
        return float(delta == 0)
    return float(2 * norm.sf(abs(delta) / np.sqrt(variance)))


def ci95(draws):
    return np.quantile(draws[1:], BOOTSTRAP["percentiles"])


def method_metrics(ids, y, predictions, settings=BOOTSTRAP):
    weights = drug_weights(y, settings)
    by_method = {}
    for name in ["final", *(model["id"] for model in SPEC["comparators"])]:
        prediction = predictions[name]
        if settings is not BOOTSTRAP:
            by_method[name] = metric_draws(y, ids, prediction, weights, settings["metric_replicates"] + 1)
            continue
        # Use the scalar RPS dot product from the Holm audit to preserve tail ties.
        parts = {}
        with threadpool_limits(1):
            for start in range(0, len(weights), 512):
                chunk = weights[start:start + 512]
                values = metric_draws(y, ids, prediction, chunk)
                if prediction.probabilities is not None:
                    values["rps"] = chunk @ rps_losses(y, prediction.probabilities) / len(y)
                for metric, draws in values.items():
                    parts.setdefault(metric, []).append(draws)
        by_method[name] = {metric: np.concatenate(chunks) for metric, chunks in parts.items()}
    records = []
    for method, metrics in by_method.items():
        for metric, draws in metrics.items():
            lower, upper = ci95(draws)
            records.append({
                "method": method, "metric": metric, "estimate": draws[0],
                "ci95_lower": lower, "ci95_upper": upper,
                "n_drugs": len(y), "n_state_2": int((y == 2).sum()),
                "bootstrap_replicates": len(draws) - 1,
            })
    return pd.DataFrame(records), by_method


def paired_metrics(y, predictions, draws_by_method):
    policy = SPEC["paired_comparisons"]
    final = policy["reference"]
    base = draws_by_method[final]
    tasks = {method: discrimination_inputs(y, prediction) for method, prediction in predictions.items()}
    rows = []
    for method, metrics in draws_by_method.items():
        if method == final:
            continue
        for metric in policy["metrics"]:
            if metric not in metrics:
                continue
            draws = base[metric] - metrics[metric]
            lower, upper = ci95(draws)
            p_bootstrap = min(1.0, 2 * min(np.mean(draws[1:] <= 0), np.mean(draws[1:] >= 0)))
            p_delong = None
            if metric.endswith("_auroc"):
                task = metric.removesuffix("_auroc")
                labels, final_score = tasks[final][task]
                p_delong = delong_p(labels, final_score, tasks[method][task][1])
            rows.append({
                "reference": final, "comparator": method, "metric": metric,
                "estimate_final": base[metric][0], "estimate_comparator": metrics[metric][0],
                "difference_final_minus_comparator": draws[0],
                "ci95_lower": lower, "ci95_upper": upper,
                "p_bootstrap": p_bootstrap, "p_delong": p_delong,
                "p_raw": p_bootstrap if p_delong is None else p_delong,
                "p_raw_method": "bootstrap_two_sided" if p_delong is None else "delong_paired",
                "in_holm_family": metric in policy["holm_metrics"],
                "bootstrap_replicates": len(draws) - 1,
            })
    results = pd.DataFrame(rows)
    in_family = results["in_holm_family"]
    require(int(in_family.sum()) == policy["holm_family_size"], "Holm family size disagrees with spec")
    results.loc[in_family, "p_holm"] = multipletests(results.loc[in_family, "p_raw"], method="holm")[1]
    return results


def export_predictions(ids, y, predictions):
    blocks = []
    for name in ["final", *(model["id"] for model in SPEC["comparators"])]:
        prediction = predictions[name]
        order = review_order(ids, prediction.ranking_score)
        rank = np.empty(len(y), dtype=int)
        rank[order] = np.arange(1, len(y) + 1)
        frame = pd.DataFrame({
            ID: ids, STATE: y, "method": name,
            "ranking_score": prediction.ranking_score, "review_rank": rank,
        })
        frame[P_COLS] = prediction.probabilities if prediction.probabilities is not None else np.nan
        blocks.append(frame.sort_values("review_rank"))
    pd.concat(blocks, ignore_index=True).to_parquet(OUT / "comparator_predictions_target.parquet", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    target_ids, target_y, target_predictions = locked_target()
    record = check_target_baseline(target_ids, target_y, target_predictions)
    print("Locked target reproduction passed.", flush=True)
    source_ids, source_y, source_predictions = fit_comparators(target_ids, target_predictions)
    check_dev_baseline(record, source_y, source_predictions)
    print("Development repeated OOF reproduction passed.", flush=True)
    target_metrics, target_draws = method_metrics(target_ids, target_y, target_predictions)
    source_metrics, _ = method_metrics(source_ids, source_y, source_predictions, SPEC["development_bootstrap"])
    paired = paired_metrics(target_y, target_predictions, target_draws)
    target_metrics.to_csv(OUT / "comparator_metrics_target.csv", index=False)
    source_metrics.to_csv(OUT / "comparator_metrics_dev_oof.csv", index=False)
    paired.to_csv(OUT / "paired_differences.csv", index=False)
    export_predictions(target_ids, target_y, target_predictions)
    print("Comparator outputs complete.", flush=True)


if __name__ == "__main__":
    main()
