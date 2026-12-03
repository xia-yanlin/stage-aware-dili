from common import *
import hashlib
from sklearn.metrics import roc_auc_score,average_precision_score

def main():
    checks={};rng=np.random.default_rng(10)
    for n in [20,80,264,812]:
        for ties in [False,True]:
            y=rng.integers(0,2,n);score=rng.normal(size=n)
            if ties:score=score.round(0)
            a,b=auc_ap(y,score)
            assert abs(a-roc_auc_score(y,score))<1e-12
            assert abs(b-average_precision_score(y,score))<1e-12
            assert delong(y,score,score)==1.
    checks['independent_sklearn_auc_ap_crosscheck_including_ties']=True
    checks['input_hashes_unchanged']=all(hashlib.sha256((DATA/n).read_bytes()).hexdigest()==h for n,h in SPEC['input_sha256'].items())
    builder=json.loads((OUT/'feature_builder_verification.json').read_text())
    checks['aggregate_builder_matches_both_frozen_matrices']=all(v['pass'] and v['max_abs_difference']<1e-12 for v in builder.values())
    label_map={'no-dili-concern':0,'ambiguous-dili-concern':1,'less-dili-concern':2,'most-dili-concern':2}
    for cohort in ['source','target']:
        frozen=pd.read_parquet(DATA/f'{cohort}_feature_matrix.parquet')
        checks[cohort+'_states_match_dilirank_2_labels']=bool(frozen.label_v2.map(label_map).eq(frozen.state).all())
    metric=pd.read_csv(OUT/'ablation_metrics.csv');diff=pd.read_csv(OUT/'ablation_paired_differences.csv')
    for cohort,expected in [('source_oof',812),('target',264)]:
        for name in ['F0','F1','F2','F3','F4','F5','case_count']:
            f=pd.read_parquet(OUT/f'{cohort}_{name}_predictions.parquet').sort_values(ID);p=f[PC].to_numpy();y=f.state.to_numpy(int)
            assert len(f)==expected and not f[ID].duplicated().any()
            assert np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(axis=1),1,atol=1e-12)
            raw=f.raw_score.to_numpy() if name=='case_count' else None
            expected_metrics={**performance(y,p,raw),**rank_metrics(y,p[:,2] if raw is None else raw,raw is not None)}
            for k,v in expected_metrics.items():
                row=metric.loc[metric.cohort.eq(cohort)&metric.method.eq(name)&metric.metric.eq(k)].iloc[0]
                assert abs(row.estimate-v)<1e-12 and row.ci_low<=row.ci_high
                assert row.bootstrap_n==(5000 if k.startswith(('hits','precision','recall')) or k=='k50' else 2000)
    checks['predictions_cohorts_probabilities_and_exported_metrics']=True
    for r in diff.itertuples():
        m=metric.loc[metric.cohort.eq(r.cohort)&metric.metric.eq(r.metric)].set_index('method')
        assert abs(r.estimate-(m.loc[r.method,'estimate']-m.loc[r.reference,'estimate']))<1e-12
        if r.metric.endswith('_auc'):assert np.isfinite(r.delong_p) and 0<=r.delong_p<=1
    checks['all_paired_point_differences_and_delong_ranges']=True
    folds=pd.read_csv(OUT/'source_cv_assignments.csv')
    assert folds.groupby(ID).size().eq(5).all()
    assert not folds.duplicated([ID,'repeat']).any()
    checks['each_source_drug_held_out_once_per_repeat']=True
    f1=json.loads((OUT/'F1_reproduction_check.json').read_text());checks['F1_close_to_original']=f1['close_within_0_003']
    shap=pd.read_csv(OUT/'dynamics_shap_share.csv').set_index('quantity')
    checks['SHAP_matches_panelC']=abs(shap.loc['dynamic_share','estimate']-shap.loc['dynamic_share','panelC_reference'])<1e-12
    for name in ['early_cutoff_metrics.csv','early_cutoff_rank_correlation.csv']:
        f=pd.read_csv(OUT/name);assert set(f.status)<=set(['DONE','BLOCKED'])
        if 'quarter' in f:quarter=set(f.quarter.dropna())
        else:quarter=set()
        if 'cohort' in f:quarter|=set(f.cohort.dropna())
        assert set(SPEC['early_cutoff']['quarters'])<=quarter
    checks['early_cutoff_explicit_status_for_each_requested_quarter']=True
    early=pd.read_csv(OUT/'early_cutoff_metrics.csv');completion=[]
    for quarter in SPEC['early_cutoff']['quarters']:
        folder=OUT/quarter
        if (folder/'target_feature_matrix.parquet').exists():
            all_drugs=pd.read_parquet(folder/'target_strict_snapshot_analysis.parquet');eligible=all_drugs.loc[all_drugs.cumulative_total_ps_cases.ge(20)]
            summary={'quarter':quarter,'frozen_n':len(all_drugs),'eligible_n':len(eligible),'state_counts':{str(k):int(v) for k,v in eligible.state.value_counts().sort_index().items()},'excluded_n':len(all_drugs)-len(eligible),'minimum_cases':int(eligible.cumulative_total_ps_cases.min())}
            (folder/'eligibility_summary.json').write_text(json.dumps(summary,indent=2))
            matrix=pd.read_parquet(folder/'target_feature_matrix.parquet')
            assert set(matrix[ID])==set(eligible[ID])
            assert np.isfinite(matrix[SPEC['feature_sets']['F0']['included']].to_numpy()).all()
            assert json.loads((folder/'snapshot_ready.json').read_text())['future_fda_dates']==0
            completion.append({'quarter':quarter,'status':'DONE',**summary})
        else:completion.append({'quarter':quarter,'status':'BLOCKED'})
    savejson(completion,'early_cutoff_completion.json')
    savejson({'checks':checks,'all_pass':all(checks.values()),'ablation_metric_rows':len(metric),'paired_difference_rows':len(diff)},'validation.json')
    assert all(checks.values())
    print('ALL VALIDATION CHECKS PASSED')

if __name__=='__main__':main()
