"""Change the six F0 serious fractions and replay the locked primary protocol."""
from scan import DATA, OUT, WP
from build import read_json
import evaluate as protocol
from evaluate import F0, ID, PROB, SPEC, np, pd, save_json
from build_feature_matrices import context_recent_features
from scan import context
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 20260826
WINNER = "catboost_full_d5"
WINNER_INDEX = 11
FOLDS = REPEATS = 5
SIX = [f"{prefix}serious_fraction_{scope}" for prefix in ("", "context_recent8_", "context_recent16_")
       for scope in ("all", "dili")]


def normalized(p):
    p = np.clip(np.asarray(p, float), 1e-10, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def replace_features(cohort, audit):
    frame = pd.read_parquet(DATA / f"{cohort}_feature_matrix.parquet").set_index(ID)
    panel = pd.read_parquet(DATA / f"{cohort}_report_context_quarter_panel.parquet")
    before = context.finalize_context_features(panel, len(frame)).merge(context_recent_features(panel),
                                                                        on=ID, validate="one_to_one")
    pd.testing.assert_frame_equal(before.set_index(ID).loc[frame.index, SIX], frame[SIX], check_exact=True)
    assert audit["cohorts"][cohort]["frozen_mapped"]["non_FDA_codes"] == []
    assert panel.outcome_known.ge(panel.serious).all()
    assert panel.dili_outcome_known.ge(panel.dili_serious).all()
    panel["serious"] = panel.outcome_known
    panel["dili_serious"] = panel.dili_outcome_known
    pooled = context.finalize_context_features(panel, len(frame))
    np.testing.assert_array_equal(pooled.serious_fraction_all, pooled.outcome_known_fraction_all)
    np.testing.assert_array_equal(pooled.serious_fraction_dili, pooled.outcome_known_fraction_dili)
    updated = pooled.merge(context_recent_features(panel), on=ID, validate="one_to_one").set_index(ID)
    corrected = frame.copy()
    corrected[SIX] = updated.loc[frame.index, SIX]
    pd.testing.assert_frame_equal(frame.drop(columns=SIX), corrected.drop(columns=SIX), check_exact=True)
    assert [c for c in corrected.columns if c in F0] == F0
    assert np.isfinite(corrected[F0].to_numpy(float)).all()
    corrected.reset_index().to_parquet(OUT / f"primary_7code_{cohort}_feature_matrix.parquet", index=False)
    differences = corrected[SIX] - frame[SIX]
    return corrected, {c: {"rows_changed": int(differences[c].ne(0).sum()),
                           "max_abs_delta": float(differences[c].abs().max())} for c in SIX}


def rps_losses(y, p):
    return ((np.cumsum(normalized(p), axis=1)[:, :2] - (y[:, None] <= np.arange(2))) ** 2)


def metrics(y, raw):
    p = normalized(raw)
    any_y = y >= 1
    any_score = p[:, 1:].sum(axis=1)
    conditional = p[any_y, 2] / any_score[any_y]
    rank = protocol.ranking_weighted(y, p[:, 2], np.ones((1, len(y)), dtype=int))
    return {
        "rps": float(rps_losses(y, raw).mean()),
        "any_auroc": float(roc_auc_score(any_y, any_score)),
        "any_auprc": float(average_precision_score(any_y, any_score)),
        "conditional_auroc": float(roc_auc_score(y[any_y] == 2, conditional)),
        "conditional_auprc": float(average_precision_score(y[any_y] == 2, conditional)),
        **{k: int(v[0]) if float(v[0]).is_integer() else float(v[0]) for k, v in rank.items()},
    }


def compare(cohort, frame, p, ref):
    y = frame.state.to_numpy(int)
    weights = protocol.draw_weights(y, 2000)
    held = ref.loc[frame.index, PROB].to_numpy()
    a, b = metrics(y, p), metrics(y, held)
    difference = (rps_losses(y, p) - rps_losses(y, held)).mean(axis=1)
    estimates = weights @ difference / len(y)
    lo, hi = np.percentile(estimates[1:], [2.5, 97.5])
    np.testing.assert_allclose(estimates[0], a["rps"] - b["rps"], atol=1e-15, rtol=0)
    output = pd.concat([frame.state, pd.DataFrame(p, index=frame.index, columns=PROB).add_prefix("seven_"),
                        ref.loc[frame.index, PROB].add_prefix("locked_")], axis=1)
    output.to_parquet(OUT / f"primary_7code_{cohort}_predictions.parquet")
    return dict(n=len(y), states=np.bincount(y, minlength=3).tolist(), seven_code=a, locked_F0=b,
                paired_delta_rps=dict(seven_code_minus_locked=a["rps"]-b["rps"], lo=float(lo), hi=float(hi),
                                      draws=2000, seed=SPEC["bootstrap"]["seed"]),
                spearman_p2_vs_locked_F0=float(spearmanr(p[:, 2], held[:, 2]).statistic),
                max_abs_probability_difference=float(np.max(np.abs(p - held))),
                max_abs_p2_difference=float(np.max(np.abs((p - held)[:, 2]))))


def evaluate_source(source):
    x, y = source[F0].to_numpy(float), source.state.to_numpy(int)
    total = np.zeros((len(y), 3))
    count = np.zeros(len(y), dtype=int)
    records = []
    for repeat in range(REPEATS):
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (tr, te) in enumerate(splitter.split(x, y)):
            fit_seed = SEED + WINNER_INDEX * 1000 + repeat * 10 + fold
            model = protocol.catboost(fit_seed).fit(x[tr], y[tr])
            np.testing.assert_array_equal(model.classes_, [0, 1, 2])
            probability = normalized(model.predict_proba(x[te]))
            total[te] += probability
            count[te] += 1
            records.append(pd.DataFrame(probability, index=source.index[te], columns=PROB).assign(
                state=y[te], repeat=repeat, fold=fold, split_seed=SEED + repeat, fit_seed=fit_seed))
        print("Primary OOF repeat", repeat + 1, "of", REPEATS, "complete", flush=True)
    np.testing.assert_array_equal(count, REPEATS)
    pd.concat(records).to_parquet(OUT / "primary_7code_source_fold_predictions.parquet")
    return total / count[:, None]


def evaluate_target(source, target):
    x, y, xt = source[F0].to_numpy(float), source.state.to_numpy(int), target[F0].to_numpy(float)
    fit_dir = WP / "models/primary_7code"
    fit_dir.mkdir(parents=True, exist_ok=True)
    ensemble = []
    for i, seed in enumerate(SPEC["full_fit_seeds"], start=1):
        model = protocol.catboost(seed).fit(x, y)
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])
        model.save_model(str(fit_dir / f"source_model_{i}.cbm"))
        ensemble.append(normalized(model.predict_proba(xt)))
        print("Primary target fit seed", seed, "complete", flush=True)
    return normalized(np.mean(ensemble, axis=0))


def main():
    audit = read_json(OUT / "outc_code_audit.json")
    source, source_details = replace_features("source", audit)
    target, target_details = replace_features("target", audit)
    assert (len(source), len(target)) == (812, 264)
    raw_oof = pd.read_parquet(DATA / "source_repeated_oof_predictions.parquet").query("model == @WINNER")
    locked_oof = raw_oof.set_index(ID)
    assert source.index.equals(locked_oof.index)
    np.testing.assert_array_equal(source.state, locked_oof.state)
    locked_oof = locked_oof[[f"probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)
    locked_target = pd.read_parquet(DATA / "target_evaluated_predictions.parquet").set_index(ID)
    assert set(target.index) == set(locked_target.index)
    locked_target = locked_target[[f"raw_probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)
    assert abs(metrics(source.state.to_numpy(), locked_oof.to_numpy())["rps"] - 0.15573107733790345) < 1e-12
    assert abs(metrics(target.state.to_numpy(), locked_target.loc[target.index].to_numpy())["rps"] -
               SPEC["preflight"]["rps"]) < 1e-12
    p_source = evaluate_source(source)
    source_result = compare("source", source, p_source, locked_oof)
    p_target = evaluate_target(source, target)
    target_result = compare("target", target, p_target, locked_target)
    save_json(OUT / "primary_7code_ot_sensitivity.json", dict(
        replaced_features=SIX, feature_changes={"source": source_details, "target": target_details},
        source_repeated_oof=source_result, target_full_fit=target_result, reference_winner=WINNER,
        cv=dict(repeats=REPEATS, folds=FOLDS, split_seeds=[SEED + r for r in range(REPEATS)],
                fit_seeds=[[SEED + WINNER_INDEX * 1000 + r * 10 + f for f in range(FOLDS)]
                           for r in range(REPEATS)], candidate_index=WINNER_INDEX),
        model=SPEC["model"], full_fit_seeds=SPEC["full_fit_seeds"]))


if __name__ == "__main__":
    main()
