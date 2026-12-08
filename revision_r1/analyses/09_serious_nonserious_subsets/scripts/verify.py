"""Verify the deliverables against locked predictions and matrix memberships."""
import ast
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import BASELINES, F0, F4, PROB, RANK_METRICS, indexed
from scan import COHORTS, DATA, OUT, SUBSETS, WP, np, pd, save_json
from build import read_json


def independent_metrics(frame, y):
    p = frame[PROB].to_numpy()
    onehot = np.eye(3)[y]
    rps = np.mean((np.cumsum(onehot, axis=1)[:, :2] - np.cumsum(p, axis=1)[:, :2])**2)
    m = y > 0
    if "raw_score" in frame:
        a = c = score = frame.raw_score.to_numpy()
    else:
        a = 1 - p[:, 0]
        c = p[:, 2] / (p[:, 1] + p[:, 2])
        score = p[:, 2]
    # Distribute hits equally over each tie group before counting the rank budget.
    ranked = pd.DataFrame({"score": score, "hits": y == 2})
    expected_hits = ranked.groupby("score")["hits"].transform("mean")
    cumulative = expected_hits.iloc[np.argsort(-score, kind="stable")].cumsum().to_numpy()
    return dict(rps_raw=rps, any_auroc=roc_auc_score(m, a), any_auprc=average_precision_score(m, a),
                conditional_auroc=roc_auc_score(y[m] == 2, c[m]),
                conditional_auprc=average_precision_score(y[m] == 2, c[m]),
                **{f"top{k}": cumulative[k-1] for k in (10, 20, 40)},
                k50=int(np.flatnonzero(cumulative >= np.ceil((y == 2).sum()/2)-1e-10)[0]+1))


def main():
    summary = read_json(OUT / "summary.json")
    assert summary["baseline"]["top40"] == 27
    assert abs(summary["baseline"]["rps_raw"]-0.1709543344885125) <= 1e-9
    target = indexed(DATA / "target_feature_matrix.parquet")
    frozen = indexed(DATA / "target_evaluated_predictions.parquet")
    predictions = {"full_report_F0": frozen[
        [f"raw_probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)}
    eligibility = {}
    matrices = []
    phenotype_counts = ["total_dili_cases", "explicit_dili_cases", "severe_dili_cases",
                        "acute_focused_dili_cases", "hepatic_term_case_mentions"]
    for c in COHORTS:
        rebuilt = sum((indexed(OUT / f"{s}_{c}_feature_matrix.parquet")[phenotype_counts]
                       for s in SUBSETS[:2]))
        expected = indexed(DATA / f"{c}_feature_matrix.parquet")[phenotype_counts]
        pd.testing.assert_index_equal(rebuilt.index, expected.index)
        np.testing.assert_array_equal(rebuilt, expected)
    bg = {r["quarter"]: np.sum(r["backgrounds"]["target"], axis=0)
          for r in read_json(OUT / "quarter_scan.json")}
    repair = read_json(DATA / "target_reaction_repair_report.json")["quarter_audit"]
    for r in repair:
        expected = (r["background_cases_with_ps_and_reaction"], r["background_hepatic_cases_with_ps_and_reaction"])
        np.testing.assert_array_equal(bg[r["quarter"]], expected)
    for s in SUBSETS:
        for c in COHORTS:
            frame = indexed(OUT / f"{s}_{c}_feature_matrix.parquet")
            assert [col for col in frame.columns if col in F0] == F0
            assert len(F0) == 196 and len(F4) == 172
            assert np.isfinite(frame[F0].to_numpy()).all()
            counts = pd.read_csv(OUT / f"reconciliation_{c}.csv").set_index(frame.index.name)
            assert not counts[["delta_size", "delta_sum"]].to_numpy().any()
            np.testing.assert_allclose(frame.log_total_cases, np.log1p(counts.loc[frame.index, f"{s}_size"]),
                                       rtol=0, atol=1e-12)
            np.testing.assert_array_equal(frame.total_dili_cases, counts.loc[frame.index, f"{s}_sum"])
            selected = frame.index[frame.log_total_cases.ge(np.log1p(20))]
            number = read_json(OUT / "feature_rebuild.json")["reconciliation"][c]["subset_counts"][s]
            assert len(selected) == number
            matrices.append(dict(subset=s, cohort=c, matrix_drugs=len(frame), threshold_drugs=len(selected)))
            if c == "target":
                eligibility[s] = selected
                np.testing.assert_array_equal(frame.state, target.loc[frame.index, "state"])
            else:
                assignments = pd.read_csv(OUT / f"{s}_source_cv_assignments.csv").set_index(frame.index.name)
                assert assignments.index.equals(selected) and set(assignments.fold) == set(range(1, 6))
        for m in ("retrained_196", "retrained_172", "locked_F0", *BASELINES):
            k = f"{s}_{m}"
            p = pd.read_parquet(OUT / f"{s}_target_{m}.parquet")
            assert p.index.equals(target.index) and "state" not in p
            predictions[k] = p
            if m.startswith("retrained"):
                path = WP / "models" / s / m
                assert len(list(path.glob("source_model_*.cbm"))) == 5
    common = eligibility["serious"].intersection(eligibility["non_serious"])
    eligible = {"common236": common, **{s+"_ge20": ids for s, ids in eligibility.items()}}
    common_metrics = pd.read_csv(OUT / "subset_metrics_common236.csv")
    full_metrics = pd.read_csv(OUT / "subset_metrics_full_threshold.csv")
    assert len(common_metrics) == 16 and len(full_metrics) == 18
    all_metrics = pd.concat([common_metrics, full_metrics])
    worst_gap = 0
    for row in all_metrics.itertuples(index=False):
        ids = eligible[row.population]
        y = target.loc[ids, "state"].to_numpy()
        assert len(ids) == row.n
        for c in range(3):
            assert (y == c).sum() == getattr(row, f"n_state_{c}")
        expected = independent_metrics(predictions[row.method].loc[ids], y)
        corrected = pd.read_parquet(OUT / f"{row.population}_{row.method}_EM_T1.parquet")
        assert corrected.index.equals(ids)
        expected["rps_EM_T1"] = independent_metrics(corrected, y)["rps_raw"]
        for metric, value in expected.items():
            delta = abs(getattr(row, metric)-value)
            worst_gap = max(worst_gap, delta)
            assert delta < 1e-10, (row.population, row.method, metric, delta)
            assert getattr(row, metric+"_lo") <= getattr(row, metric+"_hi")
    paired = pd.read_csv(OUT / "subset_paired_diffs_common236.csv")
    cm = common_metrics.set_index("method")
    assert not paired[["a", "b", "metric"]].duplicated().any()
    for r in paired.itertuples(index=False):
        assert abs(cm.loc[r.a,r.metric] - cm.loc[r.b,r.metric] - r.difference_a_minus_b) < 1e-10
        assert r.lo <= r.hi
        assert r.bootstrap_draws == (5000 if r.metric in RANK_METRICS else 2000)
        assert bool(pd.notna(r.delong_p)) == r.metric.endswith("_auroc")
        if pd.notna(r.delong_p):
            assert 0 <= r.delong_p <= 1
    for code in (WP / "scripts").glob("*.py"):
        ast.parse(code.read_text(encoding="utf-8-sig"), filename=str(code))
    save_json(OUT / "verification.json", dict(passed=True, matrices=matrices, metric_rows=len(all_metrics),
                                              phenotype_additive_columns=phenotype_counts,
                                              matching_target_later_background_quarters=len(repair),
                                              paired_rows=len(paired), maximum_point_metric_abs_gap=worst_gap))
    print("WP12D artifact verification passed", flush=True)


if __name__ == "__main__":
    main()
