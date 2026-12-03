from collections import defaultdict

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from common import *


def model_predictions(features):
    x = features[SPEC['features']].to_numpy(dtype=float)
    assert np.isfinite(x).all()
    probabilities = []
    for name in SPEC['model']['artifacts']:
        model = CatBoostClassifier()
        model.load_model(str(REPO/'models'/name))
        probabilities.append(model.predict_proba(x, thread_count=2))
    return np.mean(probabilities, axis=0)


def samples(rng, labels, membership):
    groups = [np.flatnonzero((labels == y) & (membership == flag))
              for flag in (False, True) for y in range(3)]
    selected = [rng.choice(g, size=len(g), replace=True) for g in groups]
    frozen = np.sort(np.concatenate(selected[:3]))
    expanded = np.sort(np.concatenate(selected))
    return frozen, expanded


def metrics(y, p, kind):
    if kind == 'performance':
        use = y >= 1
        condition = p[use, 2]/p[use, 1:].sum(axis=1)
        return {
            'rps': rps(y, p),
            'conditional_auroc': float(roc_auc_score(y[use] == 2, condition)),
        }
    hits = ranked_hits(y, p[:, 2])
    state2 = int(hits[-1])
    top40 = int(hits[39])
    return {
        'top40_hits': top40, 'top40_precision': top40/40, 'top40_recall': top40/state2,
        'k0.5': int(np.flatnonzero(hits >= (state2+1)//2)[0]+1),
    }


def added_features(crossers):
    cols = [ID, 'state', 'cumulative_total_ps_cases', *SPEC['features']]
    cached = pd.read_parquet(WP4/'cache/target_low.parquet', columns=cols)
    missing = set(crossers[ID]) - set(cached[ID])
    if missing:
        raise RuntimeError(f'Strict features were not found in the WP4 cache for {sorted(missing)}')
    x = crossers.merge(cached, on=[ID,'state'], validate='one_to_one')
    assert len(x) == len(crossers)
    assert x.all_candidate_strict_cases.eq(x.cumulative_total_ps_cases).all()
    return x


def main():
    require_gate()
    cross = pd.read_csv(OUT/'threshold_crossers.csv')
    cross = cross.loc[cross.cohort.eq('target') & cross.strict_threshold_status.eq('up')]
    f = target()[[ID, 'state', *PROB]]
    mat = pd.read_parquet(FROZEN/'target_feature_matrix.parquet')
    ref = f[[ID]].merge(mat, on=ID, validate='one_to_one')
    frozen_prob = model_predictions(ref)
    np.testing.assert_allclose(frozen_prob, f[PROB], atol=1e-12, rtol=0)
    scored = cross[[ID, 'compound_names', 'state', 'label_v2', 'all_candidate_strict_cases']].copy()
    if len(cross):
        x = added_features(scored)
        scored = x[scored.columns].copy()
        new_prob = model_predictions(x)
        cached = pd.read_parquet(WP4/'results/lowcount_predictions.parquet')
        audit = x[[ID]].join(pd.DataFrame(new_prob, columns=PROB))
        audit = audit.merge(cached[[ID,'full_p0','full_p1','full_p2']], on=ID, validate='one_to_one')
        np.testing.assert_allclose(audit[PROB], audit[['full_p0','full_p1','full_p2']], atol=1e-12, rtol=0)
        scored[PROB] = new_prob
    combined = pd.concat([f.assign(added=False), scored.assign(added=True)], ignore_index=True).sort_values(ID)
    assert combined[ID].is_unique
    labels, probs, membership = combined.state.to_numpy(), combined[PROB].to_numpy(float), combined.added.to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-12, rtol=0)
    combined.sort_values([PROB[2], ID], ascending=[False,True]).assign(
        expanded_rank=range(1,len(combined)+1)).to_csv(OUT/'expanded_target_predictions.csv', index=False, encoding='utf-8-sig')
    cfg = SPEC['uncertainty']
    rng = np.random.default_rng(cfg['seed'])
    rows = []
    for kind, draws in [('performance',cfg['performance_draws']),('ranking',cfg['ranking_draws'])]:
        a = metrics(labels[~membership], probs[~membership], kind)
        b = metrics(labels, probs, kind)
        simulated = defaultdict(list)
        for _ in range(draws):
            old, new = samples(rng, labels, membership)
            left = metrics(labels[old], probs[old], kind)
            right = metrics(labels[new], probs[new], kind)
            for key in left:
                simulated[key].append((left[key], right[key], right[key]-left[key]))
        alpha = (1-cfg['confidence'])/2
        for name in a:
            ci = np.quantile(simulated[name], [alpha, 1-alpha], axis=0)
            rows.append(dict(metric=name, frozen_estimate=a[name], frozen_lower95=ci[0,0], frozen_upper95=ci[1,0],
                expanded_estimate=b[name], expanded_lower95=ci[0,1], expanded_upper95=ci[1,1],
                difference=b[name]-a[name], difference_lower95=ci[0,2], difference_upper95=ci[1,2],
                bootstrap_draws=draws, bootstrap_seed=cfg['seed'], n_frozen=len(f), n_expanded=len(combined),
                added_n=len(cross), frozen_state2=int(f.state.eq(2).sum()), expanded_state2=int((labels==2).sum()),
                frozen_k50_goal=(int(f.state.eq(2).sum())+1)//2,
                expanded_k50_goal=(int((labels==2).sum())+1)//2,
                delong_p=np.nan, delong_status=('not_applicable_same_scores_on_shared_drugs_different_cohorts'
                   if name=='conditional_auroc' else 'not_applicable')))
    pd.DataFrame(rows).to_csv(OUT/'expanded_target_sensitivity.csv', index=False)
    write_json(OUT/'sensitivity_verification.json', {
        'frozen_native_prediction_max_abs_difference':float(np.abs(frozen_prob-f[PROB].to_numpy()).max()),
        'new_drugs':scored.to_dict('records'),
        'states':{str(i):{'frozen':int((labels[~membership]==i).sum()), 'added':int((labels[membership]==i).sum())} for i in range(3)},
        'delong':cfg['delong']
    })


if __name__=='__main__':
    main()
