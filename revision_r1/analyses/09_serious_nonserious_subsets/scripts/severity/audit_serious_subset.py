#!/usr/bin/env python
"""Read-only audit of the frozen WP12B cohorts, using locally installed packages."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "09_serious_nonserious_subsets"
RESULTS = MODULE / "results/severity"
FROZEN_DATA = REPO_ROOT / "02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2/outputs"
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


def case_counts(cohort):
    start = perf_counter()
    n, cutoff = COHORTS[cohort]
    matrix = read_frame(DATA / f"{cohort}_feature_matrix.parquet")
    strict = read_frame(DATA / f"{cohort}_strict_snapshot_analysis.parquet")
    context = read_frame(DATA / f"{cohort}_report_context_features.parquet")
    panel_path = DATA / f"{cohort}_report_context_quarter_panel.parquet"
    panel = pd.read_parquet(panel_path)
    fields = ["n_cases", "n_dili", "outcome_known", "dili_outcome_known", *OUTCOMES,
              *(f"dili_{outcome}" for outcome in OUTCOMES)]
    axes = {name: rows.groupby(ID)[fields].sum().sort_index() for name, rows in panel.groupby("time_axis")}
    counts = axes["first_case_visibility"]
    pd.testing.assert_frame_equal(counts, axes["selected_version_arrival"])
    for frame in (counts, strict, context):
        pd.testing.assert_index_equal(matrix.index, frame.index)
    assert len(matrix) == n and matrix.quarter.eq(cutoff).all()
    np.testing.assert_array_equal(matrix.state, strict.state)
    for total, strict_col, log_col in [("n_cases", "cumulative_total_ps_cases", "log_total_cases"),
                                      ("n_dili", "cumulative_dili_ps_cases", "log_observed_dili")]:
        np.testing.assert_array_equal(counts[total], strict[strict_col])
        np.testing.assert_array_equal(counts[total], context[total])
        np.testing.assert_allclose(np.log1p(counts[total]), matrix[log_col], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(counts.n_dili, matrix.total_dili_cases)
    for denominator, suffix, prefix in [("n_cases", "all", ""), ("n_dili", "dili", "dili_")]:
        for outcome in OUTCOMES + ["outcome_known"]:
            column = f"{outcome}_fraction_{suffix}"
            np.testing.assert_allclose(counts[f"{prefix}{outcome}"] / (counts[denominator] + 1e-12),
                                       matrix[column], rtol=0, atol=1e-12)
    membership = pd.read_csv(WP4B / f"results/eligibility/count_comparison_{cohort}.csv").set_index(ID)
    np.testing.assert_array_equal(counts.n_cases, membership.loc[matrix.index, "s6_snapshot_replay_cases"])
    counts = counts.assign(state=matrix.state, serious_cases=counts.serious, serious_hepatic_cases=counts.dili_serious,
                           non_serious_cases=counts.n_cases-counts.serious,
                           non_serious_hepatic_cases=counts.n_dili-counts.dili_serious,
                           known_non_serious_cases=counts.outcome_known-counts.serious,
                           known_non_serious_hepatic_cases=counts.dili_outcome_known-counts.dili_serious)
    rows = []
    for subset in ("serious", "non_serious", "known_non_serious"):
        total, hepatic = counts[f"{subset}_cases"], counts[f"{subset}_hepatic_cases"]
        assert total.ge(hepatic).all() and hepatic.ge(0).all()
        for basis, values in (("all_reports", total), ("hepatic_reports", hepatic)):
            for threshold in THRESHOLDS:
                eligible = values.ge(threshold)
                states = counts.loc[eligible, "state"].value_counts()
                rows.append(dict(cohort=cohort, cutoff=cutoff, subset=subset, threshold_basis=basis,
                                 min_cases=threshold, drugs=int(eligible.sum()),
                                 **{f"state_{state}": int(states.get(state, 0)) for state in range(3)},
                                 all_case_drug_pairs=int(total[eligible].sum()),
                                 hepatic_case_drug_pairs=int(hepatic[eligible].sum()),
                                 drugs_with_hepatic_reports=int(hepatic[eligible].gt(0).sum())))
    flow = dict(n=n, cutoff=cutoff, states={str(k): int(v) for k, v in counts.state.value_counts().items()},
                exact_count_seconds=perf_counter()-start, panel_rows=len(panel),
                sum_pairs={field: int(counts[field].sum()) for field in [*fields, *counts.columns[-6:]]},
                zero_hepatic_drugs=int(counts.n_dili.eq(0).sum()),
                both_ge20=int((counts.serious_cases.ge(20) & counts.non_serious_cases.ge(20)).sum()))
    return counts, rows, flow


def rowwise_correlation(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
    return np.divide((a*b).sum(axis=1), denominator, out=np.full(len(a), np.nan), where=denominator > 0)


def severity_audit(scores, counts):
    scores = scores.assign(total_case_count=counts.n_cases, hepatic_case_count=counts.n_dili)
    features = ["F0_p2", "F4_p2", "total_case_count", "hepatic_case_count", "ic025", "rank_delta"]
    metrics = []
    for outcome in [*ALL_RATES, *DILI_RATES]:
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


def simple_baselines(counts):
    start = perf_counter()
    shared = counts.serious_cases.ge(20) & counts.non_serious_cases.ge(20)
    rows = []
    for subset in ("serious", "non_serious", "known_non_serious"):
        total, hepatic = counts[f"{subset}_cases"], counts[f"{subset}_hepatic_cases"]
        for population, included in [("all_fixed", counts.state.notna()), ("shared_ge20", shared)]:
            for name, score in [("all_case_count", total), ("hepatic_case_count", hepatic),
                                ("hepatic_proportion", hepatic / total.replace(0, np.nan))]:
                s = score.loc[included].dropna()
                positive = counts.loc[s.index, "state"].eq(2).to_numpy()
                npos, nneg = int(positive.sum()), int((~positive).sum())
                auc = (rankdata(s)[positive].sum() - npos*(npos+1)/2)/(npos*nneg)
                order = np.argsort(-s.to_numpy(), kind="stable")
                # Fractional hit count averages over all permutations of the boundary tie.
                boundary = s.iloc[order[K-1]]
                above, equal = s.gt(boundary).to_numpy(), s.eq(boundary).to_numpy()
                hits = (positive & above).sum() + (K-above.sum())*(positive & equal).sum()/equal.sum()
                rows.append(dict(subset=subset, population=population, score=name, n=len(s), state2=npos,
                                 auc_state2_vs_rest=float(auc), top40_state2_stable=int(positive[order[:K]].sum()),
                                 top40_state2_tie_average=float(hits), top40_boundary_tied_drugs=int(equal.sum())))
    return dict(seconds=perf_counter()-start, rows=rows)


def sqlite_readonly(path):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError(f"Immutable SQLite reads require an empty WAL: {path}")
    return path.as_uri() + "?mode=ro&immutable=1"


def main():
    OUT.mkdir(exist_ok=True)
    os.environ.update(TMP=str(OUT), TEMP=str(OUT), SQLITE_TMPDIR=str(OUT))
    baseline, scores = verify_baseline()
    result = dict(baseline=baseline, bootstrap=dict(seed=SEED, draws=DRAWS, unit="drug", ci="percentile"),
                  cohort_counts={}, simple_baselines={})
    rows = []
    for cohort in COHORTS:
        counts, cohort_rows, flow = case_counts(cohort)
        result["cohort_counts"][cohort] = flow
        result["simple_baselines"][cohort] = simple_baselines(counts)
        rows.extend(cohort_rows)
        if cohort == "target":
            metrics, result["top40"] = severity_audit(scores, counts)
    pd.DataFrame(rows).to_csv(OUT / "subset_counts.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "severity_skew_metrics.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
