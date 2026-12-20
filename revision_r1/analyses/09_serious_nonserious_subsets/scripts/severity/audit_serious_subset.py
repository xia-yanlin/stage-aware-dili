#!/usr/bin/env python
"""Read-only audit of the frozen WP12B cohorts, using locally installed packages."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "09_serious_nonserious_subsets"
RESULTS = MODULE / "results/severity"
FROZEN_DATA = REPO_ROOT / "data/modeling_outputs"
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir


from contextlib import closing
import json
import os
import sqlite3
import sys
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import rankdata


sys.dont_write_bytecode = True
WP = MODULE
REV = WP.parents[1]
ROOT = REV.parent
PROJECT = raw_data_dir("dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite")
OUT = RESULTS
WP3 = ANALYSES / '03_ablation_circularity'
WP4 = ANALYSES / '04_lowcount_mapping'
WP4B = ANALYSES / '04_lowcount_mapping'
SPEC = json.loads((WP3 / "scripts/spec.json").read_text(encoding="utf-8"))
REPO = REPO_ROOT
DATA = FROZEN_DATA
DB = PROJECT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"
ID = "analysis_active_moiety_id"
OUTCOMES = ["serious", "death", "hospital", "life_threat"]
ALL_RATES = [f"{outcome}_fraction_all" for outcome in OUTCOMES]
DILI_RATES = [f"{outcome}_fraction_dili" for outcome in OUTCOMES]
THRESHOLDS = [20, 10, 5, 1]
COHORTS = {"source": (812, "2015Q4"), "target": (264, "2022Q4")}
SEED = 20261201
DRAWS = 5000
K = 40


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_frame(path):
    frame = pd.read_parquet(path).set_index(ID).sort_index()
    assert frame.index.is_unique, path
    return frame


def verify_baseline():
    matrix = read_frame(DATA / "target_feature_matrix.parquet")
    frozen = read_frame(DATA / "target_evaluated_predictions.parquet")
    f0 = read_frame(WP3 / "results/target_F0_predictions.parquet")
    f4 = read_frame(WP3 / "results/target_F4_predictions.parquet")
    for predictor in (frozen, f0, f4):
        pd.testing.assert_index_equal(matrix.index, predictor.index)
        np.testing.assert_array_equal(matrix.state, predictor.state)
    assert len(matrix) == COHORTS["target"][0]
    used = read_json(REPO / "models/metadata.json")["feature_columns"]
    native = []
    for j in range(1, 6):
        model = CatBoostClassifier(allow_writing_files=False)
        model.load_model(str(REPO / f"models/source_model_{j}.cbm"))
        native.append(model.predict_proba(matrix[used].to_numpy(float)))
    p = frozen[[f"raw_probability_state_{i}" for i in range(3)]].to_numpy()
    p4 = f4[[f"probability_state_{i}" for i in range(3)]].to_numpy()
    np.testing.assert_allclose(p, f0[[f"probability_state_{i}" for i in range(3)]], atol=1e-12, rtol=0)
    gap = float(np.abs(np.mean(native, axis=0) - p).max())
    assert gap < 1e-12
    removed = set(SPEC["feature_sets"]["F0"]["included"]) - set(SPEC["feature_sets"]["F4"]["included"])
    expected = {f"{prefix}{rate}" for prefix in ("", "context_recent8_", "context_recent16_")
                for rate in ALL_RATES + DILI_RATES}
    assert removed == expected
    y = matrix.state.to_numpy()
    truth_cdf = y[:, None] <= np.arange(2)
    rank0 = pd.Series(p[:, 2], index=matrix.index).rank(ascending=False, method="first").astype(int)
    rank4 = pd.Series(p4[:, 2], index=matrix.index).rank(ascending=False, method="first").astype(int)
    result = dict(n=len(matrix), expected_rps=0.1709543344885125, tolerance=1e-9,
                  rps=float(np.mean((p.cumsum(axis=1)[:, :2] - truth_cdf)**2)),
                  top40_state2=int((matrix.state.eq(2) & rank0.le(K)).sum()), native_runs=len(native),
                  native_max_abs_gap=gap, f4_rps=float(np.mean((p4.cumsum(axis=1)[:, :2] - truth_cdf)**2)),
                  f4_top40_state2=int((matrix.state.eq(2) & rank4.le(K)).sum()),
                  f4_removed_columns=sorted(removed))
    assert abs(result["rps"] - result["expected_rps"]) <= result["tolerance"] and result["top40_state2"] == 27
    scores = matrix[["state", "compound_names", "ic025", *ALL_RATES, *DILI_RATES]].assign(
        F0_p2=p[:, 2], F4_p2=p4[:, 2], rank_F0=rank0, rank_F4=rank4, rank_delta=rank0-rank4)
    print("Frozen baseline verified", result["rps"], result["top40_state2"], flush=True)
    return result, scores


def rowwise_correlation(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
    return np.divide((a*b).sum(axis=1), denominator, out=np.full(len(a), np.nan), where=denominator > 0)


def severity_audit(scores, counts):
    scores = scores.assign(total_case_count=counts.n_cases, hepatic_case_count=counts.n_dili)
    features = ["F0_p2", "F4_p2", "total_case_count", "hepatic_case_count", "ic025", "rank_delta"]
    metrics = []
    for outcome in [*ALL_RATES, "outcome_known_fraction_all"]:
        eligible = np.ones(len(scores), dtype=bool) if outcome.endswith("_all") else counts.n_dili.gt(0).to_numpy()
        x = scores.loc[eligible, [*features, outcome]].to_numpy(float)
        assert np.isfinite(x).all()
        rng = np.random.default_rng(SEED)
        indices = rng.integers(0, len(x), (DRAWS, len(x)))
        resampled = rankdata(x[indices], axis=1)
        full = rankdata(x, axis=0)[None, :, :]
        point = [rowwise_correlation(full[:, :, j], full[:, :, -1])[0] for j in range(len(features))]
        draws = [rowwise_correlation(resampled[:, :, j], resampled[:, :, -1]) for j in range(len(features))]
        for score, rho, sampled in zip(features + ["F0_minus_F4_rho"], point + [point[0]-point[1]],
                                      draws + [draws[0]-draws[1]]):
            valid = sampled[np.isfinite(sampled)]
            lo, hi = np.quantile(valid, [.025, .975])
            metrics.append(dict(score=score, severity=outcome,
                                statistic="paired_spearman_difference" if score.endswith("_rho") else "spearman",
                                n=len(x), rho=float(rho), ci95_low=float(lo), ci95_high=float(hi), valid_draws=len(valid)))
    a, b = scores.rank_F0.le(K), scores.rank_F4.le(K)
    groups = {}
    detail_fields = ["compound_names", "state", "F0_p2", "F4_p2", "rank_F0", "rank_F4", "rank_delta", *ALL_RATES]
    for name, selected in [("F0_only", a & ~b), ("F4_only", b & ~a), ("intersection", a & b)]:
        group = scores.loc[selected]
        aggregates = {c: {"mean": float(group[c].mean()), "median": float(group[c].median())} for c in ALL_RATES}
        groups[name] = dict(n=len(group), states={str(k): int(group.state.eq(k).sum()) for k in range(3)},
                            rates=aggregates, drugs=group[detail_fields].reset_index().to_dict("records"))
    rdv = scores.loc[scores.compound_names.str.contains("remdesivir", case=False), detail_fields]
    assert len(rdv) == 1
    rdv = rdv.iloc[0].to_dict()
    rdv["death_fraction_all_percentile"] = float(scores.death_fraction_all.rank(pct=True).loc[
        scores.compound_names.str.contains("remdesivir", case=False)].iloc[0])
    top = dict(k=K, overlap_count=int((a & b).sum()), overlap_fraction=float((a & b).sum()/K),
               jaccard=float((a & b).sum()/(a | b).sum()), groups=groups,
               tie_crosses_top40={col: bool(scores[col].nlargest(K+1).iloc[-2] == scores[col].nlargest(K+1).iloc[-1])
                                  for col in ("F0_p2", "F4_p2")}, remdesivir=rdv)
    return metrics, top


def sqlite_readonly(path):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError(f"Immutable SQLite reads require an empty WAL: {path}")
    return path.as_uri() + "?mode=ro&immutable=1"


def main():
    _, scores = verify_baseline()
    counts = pd.read_csv(MODULE / "results/reconciliation_target.csv").set_index(ID).loc[scores.index]
    counts = counts.rename(columns={"frozen_size": "n_cases", "frozen_sum": "n_dili"})
    matrix = read_frame(DATA / "target_feature_matrix.parquet")
    scores["outcome_known_fraction_all"] = matrix.outcome_known_fraction_all
    np.testing.assert_allclose(scores.outcome_known_fraction_all, counts.serious_size / (counts.n_cases + 1e-12))
    metrics, _ = severity_audit(scores, counts)
    pd.DataFrame(metrics).to_csv(OUT / "severity_skew_metrics.csv", index=False)
    (OUT / "subset_counts.csv").write_bytes((MODULE / "results/subset_counts.csv").read_bytes())


if __name__ == "__main__":
    main()
