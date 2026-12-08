"""Fit development-only models and evaluate frozen target predictions."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
CONFIG = Path(__file__).with_name("spec.json")

from itertools import combinations
import json
from time import perf_counter

from scan import DATA, ID, OUT, REPO, SUBSETS, UP, WP, WP3, np, pd, save_json
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys

sys.path[:0] = [str(WP3 / "scripts"), str(ANALYSES / '08_rps_calibration_burst' / 'scripts')]
from common import delong
from run_rps_decomp_and_burst import em
from build import read_json

SPEC = read_json(CONFIG)
F0 = UP["feature_sets"]["F0"]["included"]
F4 = UP["feature_sets"]["F4"]["included"]
PROB = [f"p{i}" for i in range(3)]
THRESHOLD = np.log1p(20)
BASELINES = {"case_count": "log_observed_dili", "IC025": "ic025"}
METRIC_DRAWS = SPEC["bootstrap"]["metric_draws"]
RANK_DRAWS = SPEC["bootstrap"]["ranking_draws"]
RANK_METRICS = ("top10", "top20", "top40", "k50")


def state_prior(y):
    return np.bincount(y, minlength=3) / len(y)


def catboost(seed):
    return CatBoostClassifier(**SPEC["model"], random_seed=seed, verbose=False)


def oof_plan(y):
    return list(StratifiedKFold(SPEC["cv"]["folds"], shuffle=True,
                                random_state=SPEC["cv"]["split_seed"]).split(y, y))


def baseline(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, random_state=seed))


def save_predictions(path, frame, p, raw_score=None):
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
    output = pd.DataFrame(p, index=frame.index, columns=PROB)
    if raw_score is not None:
        output["raw_score"] = raw_score
    tmp = path.with_suffix(".tmp.parquet")
    output.to_parquet(tmp)
    tmp.replace(path)
    return output


def native_models():
    models = []
    for i, seed in enumerate(SPEC["full_fit_seeds"], start=1):
        model = CatBoostClassifier()
        model.load_model(str(REPO / f"models/source_model_{i}.cbm"))
        native = model.get_all_params()
        assert native["random_seed"] == seed
        for key in ("iterations", "depth", "l2_leaf_reg", "loss_function"):
            assert native[key] == SPEC["model"][key], (i, key)
        assert abs(native["learning_rate"] - SPEC["model"]["learning_rate"]) < 1e-8
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])
        models.append(model)
    return models


def fit_subset(subset, source, target_x, frozen_models):
    preds = {}
    dev_preds = {}
    y = source.state.to_numpy(int)
    plan = oof_plan(y)
    assignments = np.empty(len(source), dtype=int)
    for fold, (_, te) in enumerate(plan):
        assignments[te] = fold + 1
    pd.DataFrame({"state": y, "fold": assignments}, index=source.index).to_csv(
        OUT / f"{subset}_source_cv_assignments.csv")
    p = np.mean([model.predict_proba(target_x[F0].to_numpy(float), thread_count=4)
                 for model in frozen_models], axis=0)
    preds["locked_F0"] = save_predictions(OUT / f"{subset}_target_locked_F0.parquet", target_x, p)
    for name, cols in (("retrained_196", F0), ("retrained_172", F4),
                       *((name, [col]) for name, col in BASELINES.items())):
        started = perf_counter()
        dest_target = OUT / f"{subset}_target_{name}.parquet"
        dest_oof = OUT / f"{subset}_source_oof_{name}.parquet"
        x = source[cols].to_numpy(float)
        xt = target_x[cols].to_numpy(float)
        is_baseline = name in BASELINES
        make = baseline if is_baseline else catboost
        oof = np.empty((len(source), 3))
        for f, (tr, te) in enumerate(plan):
            seed = SPEC["cv"]["fit_seeds"][f]
            model = make(seed).fit(x[tr], y[tr])
            np.testing.assert_array_equal(model.classes_, [0, 1, 2])
            oof[te] = model.predict_proba(x[te])
        dev_preds[name] = save_predictions(dest_oof, source, oof, x[:, 0] if is_baseline else None)
        target_ensemble = []
        if is_baseline:
            seeds = [SPEC["full_fit_seeds"][0]]
        else:
            seeds = SPEC["full_fit_seeds"]
            modeldir = WP / "models" / subset / name
            modeldir.mkdir(parents=True, exist_ok=True)
        for j, seed in enumerate(seeds, start=1):
            model = make(seed).fit(x, y)
            np.testing.assert_array_equal(model.classes_, [0, 1, 2])
            if not is_baseline:
                model.save_model(str(modeldir / f"source_model_{j}.cbm"))
            target_ensemble.append(model.predict_proba(xt))
        preds[name] = save_predictions(dest_target, target_x, np.mean(target_ensemble, axis=0),
                                       xt[:, 0] if is_baseline else None)
        print(subset, name, "5-fold OOF and target predictions", round(perf_counter()-started, 1), flush=True)
    return preds, dev_preds


def groups(score):
    order = np.argsort(-score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    return order, starts


def auc_ap_weighted(y, score, weights):
    order, starts = groups(score)
    sorted_weights = weights[:, order]
    pos = np.add.reduceat(sorted_weights * y[order], starts, axis=1)
    all_count = np.add.reduceat(sorted_weights, starts, axis=1)
    neg = all_count - pos
    n_pos = pos.sum(axis=1)
    n_neg = neg.sum(axis=1)
    auc = (pos * (n_neg[:, None] - neg.cumsum(1) + 0.5 * neg)).sum(1) / (n_pos * n_neg)
    total = all_count.cumsum(1)
    precision = np.divide(pos.cumsum(1), total, out=np.zeros_like(total, dtype=float), where=total > 0)
    return auc, (precision * pos).sum(1) / n_pos


def ranking_weighted(y, score, weights):
    order, starts = groups(score)
    w = weights[:, order]
    pos = np.add.reduceat(w * (y[order] == 2), starts, axis=1)
    n = np.add.reduceat(w, starts, axis=1)
    upto = n.cumsum(1)
    before = upto - n
    share = np.divide(pos, n, out=np.zeros_like(n, dtype=float), where=n > 0)
    result = {f"top{k}": (np.clip(k-before, 0, n) * share).sum(1) for k in (10, 20, 40)}
    pos_upto = pos.cumsum(1)
    half = np.ceil(pos_upto[:, -1] / 2)
    ix = (pos_upto >= half[:, None]).argmax(axis=1)
    rows = np.arange(len(ix))
    prior_pos = (pos_upto-pos)[rows, ix]
    result["k50"] = before[rows, ix] + np.ceil((half-prior_pos) / share[rows, ix] - 1e-12)
    return result


def draw_weights(y, count):
    rng = np.random.default_rng(SPEC["bootstrap"]["seed"])
    draws = np.ones((count + 1, len(y)), dtype=np.int16)
    for state in np.unique(y):
        ix = np.flatnonzero(y == state)
        draws[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), size=count)
    return draws


def metrics(y, frame, weights, corrected=None):
    p = frame[PROB].to_numpy()
    raw = frame["raw_score"].to_numpy() if "raw_score" in frame else None
    m = y >= 1
    any_score = p[:, 1:].sum(1)
    cond = p[:, 2] / np.maximum(any_score, 1e-15)
    ms = weights[:METRIC_DRAWS+1]
    truth = y[:, None] <= np.arange(2)

    def rps(values):
        per_drug = ((values.cumsum(axis=1)[:, :2] - truth)**2).mean(axis=1)
        return ms @ per_drug / len(y)

    scores = dict(any=any_score if raw is None else raw, conditional=cond if raw is None else raw)
    any_auc, any_ap = auc_ap_weighted(m, scores["any"], ms)
    cond_auc, cond_ap = auc_ap_weighted(y[m] == 2, scores["conditional"][m], ms[:, m])
    out = dict(rps_raw=rps(p), any_auroc=any_auc, any_auprc=any_ap,
               conditional_auroc=cond_auc, conditional_auprc=cond_ap)
    if corrected is not None:
        out["rps_EM_T1"] = rps(corrected)
        out["rps_EM_T1_minus_raw"] = out["rps_EM_T1"] - out["rps_raw"]
    out.update(ranking_weighted(y, p[:, 2] if raw is None else raw, weights))
    return out, scores


def interval(v):
    if len(v) <= 1:
        return (float(v[0]), None, None)
    low, high = np.percentile(v[1:], [2.5, 97.5])
    return float(v[0]), float(low), float(high)


def evaluate_population(name, y, predictions, priors, keep_draws=False):
    weights = draw_weights(y, RANK_DRAWS)
    estimates = {}
    score_data = {}
    em_audit = {}
    rows = []
    for method, frame in predictions.items():
        corrected, audit = em(frame[PROB].to_numpy(), priors[method], 1.0)
        em_audit[method] = {**audit, "estimated_prior": audit["estimated_prior"].tolist(),
                            "source_prior": priors[method].tolist()}
        save_predictions(OUT / f"{name}_{method}_EM_T1.parquet", frame, corrected)
        draws, scores = metrics(y, frame, weights, corrected)
        if keep_draws:
            estimates[method], score_data[method] = draws, scores
        row = dict(population=name, method=method, n=int(len(y)),
                   **{f"n_state_{state}": int((y == state).sum()) for state in range(3)})
        for metric, values in draws.items():
            row[metric], row[f"{metric}_lo"], row[f"{metric}_hi"] = interval(values)
        rows.append(row)
    return rows, estimates, score_data, em_audit


def row_correlation(a, b):
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((ac**2).sum(axis=1) * (bc**2).sum(axis=1))
    return np.divide((ac*bc).sum(axis=1), denom, out=np.full(len(denom), np.nan), where=denom > 0)


def indexed(file):
    frame = pd.read_parquet(file).set_index(ID).sort_index()
    assert frame.index.is_unique
    return frame


def paired(y, estimates, scores):
    rows = []
    any_mask = y >= 1
    for a, b in combinations(estimates, 2):
        for metric in estimates[a]:
            point, lo, hi = interval(estimates[a][metric] - estimates[b][metric])
            p = None
            if metric == "any_auroc":
                p = delong(any_mask.astype(int), scores[a]["any"], scores[b]["any"])
            if metric == "conditional_auroc":
                p = delong((y[any_mask] == 2).astype(int), scores[a]["conditional"][any_mask],
                                    scores[b]["conditional"][any_mask])
            rows.append(dict(a=a, b=b, metric=metric, difference_a_minus_b=point, lo=lo, hi=hi, delong_p=p,
                             bootstrap_draws=RANK_DRAWS if metric in RANK_METRICS else METRIC_DRAWS))
    return rows


def severity(population, ids, target, predictions):
    y = target.loc[ids, "state"].to_numpy(int)
    rng = np.random.default_rng(SPEC["bootstrap"]["seed"])
    resamples = [rng.choice(ix, size=(RANK_DRAWS, len(ix)), replace=True)
                 for state in range(3) if len(ix := np.flatnonzero(y == state))]
    draws = np.concatenate([np.arange(len(y))[None, :], np.sort(np.concatenate(resamples, axis=1), axis=1)])
    markers = ("serious_fraction_all", "outcome_known_fraction_all", "death_fraction_all",
               "hospital_fraction_all", "life_threat_fraction_all")
    marker_ranks = {m: rankdata(target.loc[ids, m].to_numpy()[draws], axis=1) for m in markers}
    pairs = [("full_report_F0", "full_report_F4")] + [
        (f"{s}_retrained_196", f"{s}_retrained_172") for s in SUBSETS
    ]
    rows = []
    for a, b in pairs:
        p, q = (predictions[name].loc[ids, "p2"].to_numpy() for name in (a, b))
        p_rank, q_rank = rankdata(-p[draws], axis=1), rankdata(-q[draws], axis=1)
        rank_delta = rankdata(p_rank - q_rank, axis=1)
        for marker, ranks in marker_ranks.items():
            rho_a = row_correlation(-p_rank, ranks)
            rho_b = row_correlation(-q_rank, ranks)
            for statistic, v in (("rho_196", rho_a), ("rho_172", rho_b), ("rho_196_minus_172", rho_a - rho_b),
                                 ("rho_rank_delta", row_correlation(rank_delta, ranks))):
                valid = v[1:][np.isfinite(v[1:])]
                defined = bool(np.isfinite(v[0]))
                point, lo, hi = interval(np.r_[v[0], valid]) if defined else (None, None, None)
                rows.append(dict(population=population, n=len(ids), a=a, b=b, marker=marker, statistic=statistic,
                                 value=point, lo=lo, hi=hi, valid_bootstrap_draws=len(valid),
                                 status="defined" if defined else "constant rank input"))
    return pd.DataFrame(rows)


def main():
    rebuilt = read_json(OUT / "feature_rebuild.json")
    for check in rebuilt["reconciliation"].values():
        assert not any(check["background_abs_delta"].values())
        assert check["max_per_drug_total_abs_delta"] == check["max_per_drug_hepatic_abs_delta"] == 0
    assert len(F0) == 196 and len(F4) == 172 and [c for c in F0 if c in F4] == F4
    frozen_models = native_models()
    source = indexed(DATA / "source_feature_matrix.parquet")
    target = indexed(DATA / "target_feature_matrix.parquet")
    assert (len(source), len(target)) == (812, 264) and source.index.intersection(target.index).empty
    full_prior = state_prior(source.state.to_numpy(int))
    locked = indexed(DATA / "target_evaluated_predictions.parquet")
    assert target.index.equals(locked.index)
    full = locked[[f"raw_probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)
    native = np.mean([model.predict_proba(target[F0].to_numpy(float), thread_count=4)
                      for model in frozen_models], axis=0)
    np.testing.assert_allclose(native, full.to_numpy(), rtol=0, atol=1e-12)
    point, _ = metrics(target.state.to_numpy(int), full, np.ones((1, len(target)), dtype=int))
    assert abs(point["rps_raw"][0] - SPEC["preflight"]["rps"]) <= SPEC["preflight"]["rps_atol"]
    assert point["top40"][0] == SPEC["preflight"]["top40"]
    baseline = dict(rps_raw=float(point["rps_raw"][0]), top40=int(point["top40"][0]),
                    max_abs_native_probability_delta=float(np.max(np.abs(native - full.to_numpy()))))
    predictions = {"full_report_F0": full}
    priors = {"full_report_F0": full_prior}
    source_subsets, target_xs, eligible, cv = {}, {}, {}, []
    for subset in SUBSETS:
        source_subsets[subset] = indexed(OUT / f"{subset}_source_feature_matrix.parquet").query(
            "log_total_cases >= @THRESHOLD")
        target_xs[subset] = indexed(OUT / f"{subset}_target_feature_matrix.parquet").drop(columns="state")
        eligible[subset] = target_xs[subset].index[target_xs[subset].log_total_cases.ge(THRESHOLD)]
    common = eligible["serious"].intersection(eligible["non_serious"])
    common_name = f"common{len(common)}"
    common_state2 = int(target.loc[common, "state"].eq(2).sum())
    assert (len(common), common_state2) == (236, 47)
    print(f"{common_name}, State 2 = {common_state2}, expected (236, 47)", flush=True)
    populations = {common_name: common, **{f"{s}_ge20": ids for s, ids in eligible.items()}}
    membership = pd.DataFrame({"state": target.state,
                               **{name: target.index.isin(ids) for name, ids in populations.items()}})
    membership.to_csv(OUT / "target_population_membership.csv")
    for subset in SUBSETS:
        development = source_subsets[subset]
        pr, oof = fit_subset(subset, development, target_xs[subset], frozen_models)
        y = development.state.to_numpy(int)
        for method, frame in pr.items():
            key = f"{subset}_{method}"
            predictions[key] = frame
            priors[key] = full_prior if method == "locked_F0" else state_prior(y)
        for method, frame in oof.items():
            point, _ = metrics(y, frame, np.ones((1, len(y)), dtype=int))
            cv.append(dict(subset=subset, method=method, n=len(y), folds=SPEC["cv"]["folds"],
                           **{key: float(value[0]) for key, value in point.items()}))
    pd.DataFrame(cv).to_csv(OUT / "development_oof_metrics.csv", index=False)
    metric_rows, diffs, em_detail = [], [], {}
    for name, ids in populations.items():
        y = target.loc[ids, "state"].to_numpy(int)
        subsets = SUBSETS if name == common_name else (name.removesuffix("_ge20"),)
        methods = {"full_report_F0": full.loc[ids]}
        for subset in subsets:
            for method in ("locked_F0", "retrained_196", "retrained_172", *BASELINES):
                key = f"{subset}_{method}"
                methods[key] = predictions[key].loc[ids]
        rows, est, scores, em_detail[name] = evaluate_population(name, y, methods, priors, keep_draws=True)
        differences = [dict(population=name, **row) for row in paired(y, est, scores)]
        metric_rows.extend(rows)
        diffs.extend(differences)
        if name == common_name:
            pd.DataFrame(rows).to_csv(OUT / f"subset_metrics_{name}.csv", index=False)
            pd.DataFrame(differences).to_csv(OUT / f"subset_paired_diffs_{name}.csv", index=False)
        print(name, "evaluation complete", flush=True)
    pd.DataFrame(metric_rows).query("population != @common_name").to_csv(OUT / "subset_metrics_full_threshold.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "subset_paired_diffs_all_populations.csv", index=False)
    f4 = indexed(REPO / "revision_r1/analyses/03_ablation_circularity/results/target_F4_predictions.parquet")
    assert target.index.equals(f4.index)
    predictions["full_report_F4"] = f4[[f"probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)
    severity("target264", target.index, target, predictions).to_csv(OUT / "severity_skew_metrics.csv", index=False)
    severity(common_name, common, target, predictions).to_csv(OUT / "severity_skew_common236.csv", index=False)
    save_json(OUT / "summary.json", dict(
        baseline=baseline, counts={name: dict(n=len(ids), states=[int(target.loc[ids, "state"].eq(s).sum())
                                                               for s in range(3)])
                                   for name, ids in populations.items()},
        common_expected=dict(n=236, state2=47), common_matches_expected=(len(common), common_state2) == (236, 47),
        common_ot_only_ge20=len(common.intersection(eligible["serious_ot_only"])),
        common_ot_only_below20=len(common.difference(eligible["serious_ot_only"])),
        bootstrap=SPEC["bootstrap"], EM_T1=em_detail, cv=SPEC["cv"], model=SPEC["model"],
        full_fit_seeds=SPEC["full_fit_seeds"],
        procedure="WP12D metrics, EM, stratified paired draws, expected tie ranks, and two-sided DeLong. "
                  "Full-target scoring supports severity correlations. The common population is defined by serious "
                  "and non-serious eligibility; its OT-only results include drugs below the OT-only threshold."))


if __name__ == "__main__":
    main()
