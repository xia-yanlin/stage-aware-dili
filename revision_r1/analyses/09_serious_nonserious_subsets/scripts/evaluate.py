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
DATASETS = {"common231": 231, "serious_ge20": 235, "non_serious_ge20": 259,
            "non_serious_coded_ge20": 222}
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
        if dest_target.is_file() and dest_oof.is_file():
            preds[name] = pd.read_parquet(dest_target)
            dev_preds[name] = pd.read_parquet(dest_oof)
            print(subset, name, "resumed", flush=True)
            continue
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


def comparisons():
    pairs = []
    for size in (196, 172):
        model = f"retrained_{size}"
        pairs.append((f"serious_{model}", f"non_serious_{model}"))
        for subset in SUBSETS[:2]:
            retrained = f"{subset}_{model}"
            pairs.extend((retrained, f"{subset}_{b}") for b in BASELINES)
            pairs.append(("full_report_F0", retrained))
    for subset in SUBSETS[:2]:
        pairs.append((f"{subset}_retrained_196", f"{subset}_retrained_172"))
        pairs.append(("full_report_F0", f"{subset}_locked_F0"))
    pairs.append(("serious_locked_F0", "non_serious_locked_F0"))
    return pairs


def paired_differences(y, estimates, scores):
    rows = []
    for a, b in comparisons():
        for metric in estimates[a]:
            point, lo, hi = interval(estimates[a][metric] - estimates[b][metric])
            p_value = None
            if metric == "any_auroc":
                p_value = delong((y >= 1).astype(int), scores[a]["any"], scores[b]["any"])
            if metric == "conditional_auroc":
                mask = y >= 1
                p_value = delong((y[mask] == 2).astype(int),
                                 scores[a]["conditional"][mask], scores[b]["conditional"][mask])
            rows.append(dict(a=a, b=b, metric=metric, difference_a_minus_b=point, lo=lo, hi=hi,
                             delong_p=p_value, bootstrap_draws=RANK_DRAWS if metric in RANK_METRICS else METRIC_DRAWS))
    return rows


def row_correlation(a, b):
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((ac**2).sum(axis=1) * (bc**2).sum(axis=1))
    return np.divide((ac*bc).sum(axis=1), denom, out=np.full(len(denom), np.nan), where=denom > 0)


def severity_audit(y, ids, frozen_target, predictions):
    """Compare marker inclusion with observed full-report severity fractions."""
    rng = np.random.default_rng(SPEC["bootstrap"]["seed"])
    samples = [np.arange(len(y))[None, :]]
    samples.append(np.sort(np.concatenate(
        [rng.choice(ix, size=(RANK_DRAWS, len(ix)), replace=True)
         for state in range(3) if len(ix := np.flatnonzero(y == state))], axis=1), axis=1))
    draws = np.concatenate(samples)
    pair_names = [(f"{s}_retrained_196", f"{s}_retrained_172") for s in SUBSETS[:2]]
    pair_names.insert(0, ("full_report_F0", "full_report_F4"))
    rows = []
    for a, b in pair_names:
        p, q = (predictions[x].loc[ids, "p2"].to_numpy() for x in (a, b))
        r_p, r_q = rankdata(-p[draws], axis=1), rankdata(-q[draws], axis=1)
        for marker in ("serious", "death", "hospital", "life_threat"):
            severity = frozen_target.loc[ids, f"{marker}_fraction_all"].to_numpy()
            r_sev = rankdata(severity[draws], axis=1)
            rho_a = row_correlation(-r_p, r_sev)
            rho_b = row_correlation(-r_q, r_sev)
            rho_rank_delta = row_correlation(rankdata(r_p-r_q, axis=1), r_sev)
            for quantity, v in (("rho_196", rho_a), ("rho_172", rho_b),
                                ("rho_196_minus_172", rho_a-rho_b), ("rho_rank_delta", rho_rank_delta)):
                valid = v[1:][np.isfinite(v[1:])]
                pnt, lo, hi = interval(np.r_[v[0], valid]) if np.isfinite(v[0]) else (None, None, None)
                rows.append(dict(a=a, b=b, marker=marker, statistic=quantity, value=pnt, lo=lo, hi=hi,
                                 valid_bootstrap_draws=len(valid),
                                 status="defined" if np.isfinite(v[0]) else "constant rank input"))
    pd.DataFrame(rows).to_csv(OUT / "severity_skew_common231.csv", index=False)


def indexed(file):
    frame = pd.read_parquet(file).set_index(ID).sort_index()
    assert frame.index.is_unique
    return frame


def main():
    rebuilt = read_json(OUT / "feature_rebuild.json")
    for check in rebuilt["reconciliation"].values():
        assert not any(check["background_abs_delta"].values())
        assert check["max_per_drug_total_abs_delta"] == check["max_per_drug_hepatic_abs_delta"] == 0
    assert len(F0) == 196 and len(F4) == 172 and [c for c in F0 if c in F4] == F4
    frozen_models = native_models()
    source_full = indexed(DATA / "source_feature_matrix.parquet")
    target_full = indexed(DATA / "target_feature_matrix.parquet")
    prior_full = state_prior(source_full.state.to_numpy(int))
    fit_priors = {"full_report_F0": prior_full}
    frozen_predictions = indexed(DATA / "target_evaluated_predictions.parquet")
    assert target_full.index.equals(frozen_predictions.index)
    predictions = {"full_report_F0": frozen_predictions[
        [f"raw_probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)}
    subsets = {}
    cv_rows = []
    for subset in SUBSETS:
        source = indexed(OUT / f"{subset}_source_feature_matrix.parquet").query("log_total_cases >= @THRESHOLD")
        target_x = indexed(OUT / f"{subset}_target_feature_matrix.parquet").drop(columns="state").query(
            "log_total_cases >= @THRESHOLD")
        assert set(source.index).isdisjoint(target_x.index)
        subsets[subset] = target_x.index
        pred, oof = fit_subset(subset, source, target_x, frozen_models)
        y_source = source.state.to_numpy(int)
        prior_sub = state_prior(y_source)
        for m, p in pred.items():
            key = f"{subset}_{m}"
            predictions[key] = p
            fit_priors[key] = prior_full if m == "locked_F0" else prior_sub
        for m, p in oof.items():
            point, _ = metrics(y_source, p, np.ones((1, len(y_source)), dtype=int))
            cv_rows.append(dict(subset=subset, method=m, n=len(y_source), folds=SPEC["cv"]["folds"],
                                **{k: float(v[0]) for k, v in point.items()}))
    pd.DataFrame(cv_rows).to_csv(OUT / "development_oof_metrics.csv", index=False)
    common = subsets["serious"].intersection(subsets["non_serious"])
    groups = {"common231": common, **{s+"_ge20": idx for s, idx in subsets.items()}}
    assert len(common) == DATASETS["common231"] and int(target_full.loc[common, "state"].eq(2).sum()) == 48
    assert all(len(idx) == DATASETS[name] for name, idx in groups.items())
    full_rows = []
    em_details = {}
    for population, ids in groups.items():
        y = target_full.loc[ids, "state"].to_numpy(int)
        dataset_subsets = SUBSETS[:2] if population == "common231" else (population.removesuffix("_ge20"),)
        names = ["full_report_F0"] + [
            f"{subset}_{method}" for subset in dataset_subsets
            for method in ("locked_F0", "retrained_196", "retrained_172", *BASELINES)
        ]
        methods = {name: predictions[name].loc[ids] for name in names}
        assert len(methods) == (11 if population == "common231" else 6), list(methods)
        rows, draws, scores, em_info = evaluate_population(population, y, methods, fit_priors,
                                                          keep_draws=population == "common231")
        em_details[population] = em_info
        if population == "common231":
            pd.DataFrame(rows).to_csv(OUT / "subset_metrics_common231.csv", index=False)
            pd.DataFrame(paired_differences(y, draws, scores)).to_csv(
                OUT / "subset_paired_diffs_common231.csv", index=False)
            f4_probs = indexed(WP3 / "results/target_F4_predictions.parquet")
            predictions["full_report_F4"] = f4_probs[
                [f"probability_state_{i}" for i in range(3)]].set_axis(PROB, axis=1)
            severity_audit(y, ids, target_full, predictions)
            del predictions["full_report_F4"]
        else:
            full_rows.extend(rows)
        print(population, "complete", flush=True)
    pd.DataFrame(full_rows).to_csv(OUT / "subset_metrics_full_threshold.csv", index=False)
    save_json(OUT / "summary.json", dict(
        baseline=read_json(OUT / "baseline.json"), **rebuilt, EM_T1=em_details,
        counts={k: dict(n=len(v), states=target_full.loc[v, "state"].value_counts().sort_index().tolist())
                for k, v in groups.items()},
        protocol=dict(cv=SPEC["cv"], bootstrap=SPEC["bootstrap"],
                      raw_baselines="One scaled multinomial logit per score for RPS (log1p count or IC025); raw scores for discrimination and ranking",
                      ranked_utility="Expected hits under uniform tie breaking within tied score groups; K0.5 uses the first integer K with expected hits reaching half of State 2, rounded up",
                      paired_auc="Unadjusted two-sided DeLong p-values",
                      bootstrap_em="Conditional intervals with EM prior held fixed at the unlabeled population estimate",
                      coded_sensitivity="Complete matrices, retraining, OOF, frozen transfer and baselines")))
    print("Evaluation outputs ready", flush=True)


if __name__ == "__main__":
    main()
