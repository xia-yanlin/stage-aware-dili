"""Reconcile reconstructed cases, then run the frozen feature builders."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import sqlite3

from scan import (CACHE, COHORTS, DATA, ID, OUT, REPO, SUBSETS, UP, context,
                  np, pd, save_json)
import build_feature_matrices as matrix
import build_snapshot_panels as snap


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def combine(cohort, suffix):
    return pd.concat([pd.read_parquet(path) for path in
                      sorted(CACHE.glob(f"{cohort}_*_{suffix}.parquet"))], ignore_index=True)


def split_cases(frame, subset):
    selection = {"serious": frame.subset_code.ne(0),
                 "non_serious": frame.subset_code.eq(0),
                 "serious_ot_only": frame.subset_code.eq(2)}
    return frame.loc[selection[subset]]


def reconcile(cohort, scan_rows):
    frozen = pd.read_parquet(DATA / f"{cohort}_strict_snapshot_analysis.parquet").set_index(ID).sort_index()
    old_context = pd.read_parquet(DATA / f"{cohort}_report_context_quarter_panel.parquet")
    cases = combine(cohort, "cases")
    outside = ~cases[ID].isin(frozen.index)
    excluded_replay = dict(drugs=int(cases.loc[outside, ID].nunique()),
                           drug_case_pairs=int(outside.sum()),
                           hepatic_drug_case_pairs=int(cases.loc[outside, "is_dili"].sum()))
    cases = cases.loc[~outside].copy()
    pt = combine(cohort, "pt").drop_duplicates()
    pt = pt.loc[pt.case_id.isin(cases.case_id)]
    assert not cases.duplicated([ID, "case_id"]).any()
    assert not cases.groupby("case_id").is_dili.nunique().gt(1).any()
    assert not cases.groupby("case_id").subset_code.nunique().gt(1).any()
    assert set(cases.loc[cases.is_dili.eq(1), "case_id"]) == set(pt.case_id)
    context_rows = combine(cohort, "context")
    context_panel = context_rows.loc[context_rows[ID].isin(frozen.index)].groupby(
        ["subset", "time_axis", ID, "quarter_index"], as_index=False
    )[context.BASE_SUMS].sum()
    key = ["time_axis", ID, "quarter_index"]
    cols = ["n_cases", "n_dili", "serious", "death", "hospital", "life_threat",
            "dili_serious", "dili_death", "dili_hospital", "dili_life_threat",
            "outcome_known", "dili_outcome_known"]
    original = old_context.set_index(key)[context.BASE_SUMS].sort_index()
    # In the audited cohorts every nonempty outcome is one of the seven codes.
    original["serious"] = original.outcome_known
    original["dili_serious"] = original.dili_outcome_known
    recombined = context_panel.loc[context_panel.subset.ne("serious_ot_only")].groupby(key)[context.BASE_SUMS].sum()
    orig_aligned, rebuilt_aligned = original.align(recombined, fill_value=0)
    context_differences = (orig_aligned - rebuilt_aligned).abs().max()
    initial_bg = np.sum([r["backgrounds"][cohort] for r in scan_rows if cohort in r["backgrounds"]], axis=0)
    reference_file = ("source_snapshot_report.json" if cohort == "source" else "target_reaction_repair_report.json")
    report = read_json(DATA / reference_file)["background"]
    expected_bg = np.array([report["background_N"], report["background_hepatic_events"]])
    bg = dict(zip(SUBSETS, [initial_bg[1]+initial_bg[2], initial_bg[0], initial_bg[2]]))
    counts = {}
    for subset in SUBSETS:
        sub = split_cases(cases, subset)
        counts[subset] = sub.groupby(ID).is_dili.agg(["size", "sum"]).reindex(frozen.index, fill_value=0)
    expected = frozen[["cumulative_total_ps_cases", "cumulative_dili_ps_cases"]].set_axis(["size", "sum"], axis=1)
    delta = counts["serious"] + counts["non_serious"] - expected
    checks = dict(
        excluded_noncohort_replay=excluded_replay,
        background_expected=dict(zip(("N", "E"), expected_bg.tolist())),
        background_by_subset={s: dict(zip(("N", "E"), v.tolist())) for s, v in bg.items()},
        background_abs_delta=dict(zip(("N", "E"), np.abs(initial_bg.sum(axis=0)-expected_bg).tolist())),
        max_per_drug_total_abs_delta=int(delta["size"].abs().max()),
        max_per_drug_hepatic_abs_delta=int(delta["sum"].abs().max()),
        max_quarterly_context_abs_delta={k: float(v) for k, v in context_differences.items()},
        subset_counts={s: int(c["size"].ge(20).sum()) for s, c in counts.items()},
        both_ge20=int((counts["serious"]["size"].ge(20) & counts["non_serious"]["size"].ge(20)).sum()),
    )
    audit_rows = frozen[["state"]].join(expected.add_prefix("frozen_"))
    for s, count in counts.items():
        audit_rows = audit_rows.join(count.add_prefix(s+"_"))
    audit_rows.join(delta.add_prefix("delta_")).to_csv(OUT / f"reconciliation_{cohort}.csv")
    save_json(OUT / f"reconciliation_{cohort}.json", checks)
    assert not delta.to_numpy().any(), (cohort, checks)
    assert (initial_bg.sum(axis=0) == expected_bg).all(), (cohort, checks)
    assert not context_differences[cols].any(), (cohort, checks)
    reference = {"source": [790, 606, 717, 600], "target": [250, 249, 222, 236]}
    assert [*checks["subset_counts"].values(), checks["both_ge20"]] == reference[cohort], checks
    print(cohort, "all count gates passed", checks["background_expected"], flush=True)
    return frozen, cases, pt, context_panel, bg, checks


def assemble(cohort, frozen, cases, pt, context_panel, bg, checks):
    identities = frozen.index.tolist()
    frozen_cols = read_json(REPO / "models/metadata.json")["feature_columns"]
    assert UP["feature_sets"]["F0"]["included"] == frozen_cols
    assert len(frozen_cols) == 196
    cutoff = COHORTS[cohort]
    constant = {}
    for subset in SUBSETS:
        chosen = split_cases(cases, subset)
        chosen_cases = chosen[["case_id", "version_source_ordinal", "is_dili"]].drop_duplicates("case_id")
        chosen_pt = pt.loc[pt.case_id.isin(chosen_cases.case_id)]
        chosen_cases = chosen_cases.merge(chosen_pt.groupby("case_id").size().rename("hepatic_pt_breadth"),
                                          on="case_id", how="left", validate="one_to_one")
        chosen_cases["hepatic_pt_breadth"] = chosen_cases.hepatic_pt_breadth.fillna(0).astype(int)
        folder = CACHE / subset
        folder.mkdir(exist_ok=True)
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            chosen[[ID, "case_id", "first_source_ordinal"]].to_sql("drug_cases", db, index=False)
            chosen_cases[["case_id", "is_dili", "hepatic_pt_breadth"]].to_sql("case_phenotype", db, index=False)
            chosen_cases[["case_id", "version_source_ordinal"]].rename(
                columns={"version_source_ordinal": "source_ordinal"}).to_sql("snapshot_cases", db, index=False)
            chosen_pt.to_sql("case_pt", db, index=False)
            pd.DataFrame({ID: identities}).to_sql("cohort_identity", db, index=False)
            with closing(sqlite3.connect(":memory:", uri=True)) as raw:
                from scan import attach, snapshot
                attach(raw, "snap", snapshot(cohort))
                pd.read_sql_query("SELECT pt FROM snap.frozen_term", raw).to_sql("frozen_term", db, index=False)
            db.executescript("""
                CREATE INDEX drug_id_first ON drug_cases(analysis_active_moiety_id,first_source_ordinal,case_id);
                CREATE UNIQUE INDEX case_phenotype_id ON case_phenotype(case_id);
                CREATE UNIQUE INDEX snapshot_case_id ON snapshot_cases(case_id);
                CREATE UNIQUE INDEX case_pt_id ON case_pt(case_id,pt);
            """)
            N, E = map(int, bg[subset])
            dispro = snap.disproportionality_table(db, identities, dict(background_N=N, background_hepatic_events=E))
            panel = snap.build_quarter_panel(db, identities, cutoff)
            composition = snap.phenotype_composition(db, identities)
            semantic = context.phenotype_subsets(db)
        context_sub = context_panel.loc[context_panel.subset.eq(subset)].drop(columns="subset").copy()
        missing = sorted(set(identities) - set(context_sub[ID]))
        if missing:
            zero = pd.DataFrame({ID: missing, "quarter_index": cutoff, **{c: 0 for c in context.BASE_SUMS}})
            context_sub = pd.concat([context_sub, zero.assign(time_axis="first_case_visibility"),
                                    zero.assign(time_axis="selected_version_arrival")], ignore_index=True)
        context_sub["quarter"] = context_sub.quarter_index.map(context.quarter_name)
        context_features = context.finalize_context_features(context_sub, len(identities)).merge(
            semantic, on=ID, validate="one_to_one")
        final = panel.loc[panel.quarter_index.eq(cutoff)].copy()
        # Match the frozen strict output: quarter axes' breadth/version fields are
        # kept in the panel and represented by derived features in the matrix.
        excluded = list(dispro.columns[1:]) + list(composition.columns[1:]) + list(final.columns[1:])
        metadata_extra = frozen.drop(columns=excluded, errors="ignore").reset_index()
        analysis = metadata_extra.merge(final, on=ID, validate="one_to_one").merge(
            dispro, on=ID, validate="one_to_one").merge(composition, on=ID, validate="one_to_one")
        for suffix, frame in (("strict_snapshot_analysis", analysis), ("strict_snapshot_quarter_panel", panel),
                              ("report_context_features", context_features), ("report_context_quarter_panel", context_sub)):
            matrix.atomic_parquet(frame, folder / f"{cohort}_{suffix}.parquet")
        print(cohort, subset, "frozen input tables reconstructed", flush=True)
    return checks


def build_cohort(cohort):
    return assemble(cohort, *reconcile(cohort, read_json(OUT / "quarter_scan.json")))


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        checks = dict(zip(COHORTS, pool.map(build_cohort, COHORTS)))
    rows = []
    for cohort in COHORTS:
        counts = pd.read_csv(OUT / f"reconciliation_{cohort}.csv")
        for subset in SUBSETS:
            for threshold in (20, 10, 5, 1):
                states = counts.loc[counts[f"{subset}_size"] >= threshold, "state"]
                rows.append(dict(cohort=cohort, subset=subset, threshold=threshold, n=len(states),
                                 **{f"n_state_{i}": int(states.eq(i).sum()) for i in range(3)}))
    pd.DataFrame(rows).to_csv(OUT / "subset_counts.csv", index=False)
    details = {}
    for subset in SUBSETS:
        matrix.OUTPUT = CACHE / subset
        s = pd.read_parquet(matrix.OUTPUT / "source_strict_snapshot_analysis.parquet")
        prior = float(s.cumulative_dili_ps_cases.sum() / s.cumulative_total_ps_cases.sum())
        details[subset] = dict(source_smoothing_prior=prior, constant_columns={},
                               numerically_constant_at_1e_12={})
        for cohort in COHORTS:
            frame, blocks = matrix.build(cohort, prior)
            columns = sorted(set(sum(blocks.values(), [])))
            assert columns == UP["feature_sets"]["F0"]["included"], (
                sorted(set(columns) - set(UP["feature_sets"]["F0"]["included"])),
                sorted(set(UP["feature_sets"]["F0"]["included"]) - set(columns)))
            assert frame[ID].is_unique
            selected = frame.loc[frame.log_total_cases.ge(np.log1p(20)), columns]
            assert len(selected) == checks[cohort]["subset_counts"][subset]
            ranges = selected.max() - selected.min()
            details[subset]["constant_columns"][cohort] = ranges[ranges.eq(0)].index.tolist()
            details[subset]["numerically_constant_at_1e_12"][cohort] = ranges[
                ranges.gt(0) & ranges.le(1e-12)].index.tolist()
            matrix.atomic_parquet(frame.sort_values(ID), OUT / f"{subset}_{cohort}_feature_matrix.parquet")
    save_json(OUT / "feature_rebuild.json", dict(reconciliation=checks, feature_details=details))
    print("All feature matrices ready", flush=True)


if __name__ == "__main__":
    main()
