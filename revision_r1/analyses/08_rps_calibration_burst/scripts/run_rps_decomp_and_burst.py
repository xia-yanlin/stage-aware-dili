"""Offline WP12C. All writes confined to this package; no original modules imported."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "08_rps_calibration_burst"
RESULTS = MODULE / "results"
FROZEN_DATA = REPO_ROOT / "data/modeling_outputs"

import json, hashlib, sys, importlib.metadata
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

W = MODULE
R = W.parents[1]
O = RESULTS
ID = 'analysis_active_moiety_id'
PC = [f'probability_state_{c}' for c in range(3)]
INPUTS = set()
SEED = 20261201

def read(p):
    p = Path(p); INPUTS.add(p)
    if p.suffix == '.json': return json.loads(p.read_text(encoding='utf-8-sig'))
    return pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)

def savej(p, x):
    def default(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=default, allow_nan=False)+'\n', encoding='utf-8')

def align(d, ids, y=None):
    assert d[ID].is_unique and set(d[ID]) == set(ids)
    d = d.set_index(ID).loc[ids]
    if y is not None: assert np.array_equal(d.state, y)
    return d

def loss(y, p):
    return ((p.cumsum(1)[:, :2] - (y[:, None] <= np.arange(2)))**2).mean(1)

def ranks(p, ids):
    order = np.lexsort((np.asarray(ids, str), -p))
    r = np.empty(len(p), int); r[order] = np.arange(1, len(p)+1)
    return r

def ece(y, p):
    b = np.minimum((p*10).astype(int), 9)
    return sum(np.abs(np.sum(y[b==k]-p[b==k])) for k in range(10))/len(y)

def metrics(y, p, ids):
    a = p[:, 1:].sum(1); m = y>=1; c = p[m, 2]/a[m]
    h = (y[np.argsort(ranks(p[:, 2], ids))]==2).cumsum()
    return dict(rps=loss(y,p).mean(), conditional_auroc=roc_auc_score(y[m]==2,c),
                conditional_auprc=average_precision_score(y[m]==2,c),
                conditional_ece=ece((y[m]==2).astype(float),c), any_ece=ece(m.astype(float),a),
                top10=int(h[9]), top20=int(h[19]), top40=int(h[39]),
                k50=int(np.flatnonzero(h>=np.ceil(sum(y==2)/2))[0]+1),
                **{f'mean_p{k}':p[:,k].mean() for k in range(3)})

def em(p, prior, temperature):
    # Literal WP5 algorithm: same clipping (including upper clip), shrinkage and stop rule.
    t = softmax(np.log(np.clip(p,1e-10,1))/temperature, axis=1)
    q = prior.copy()
    for it in range(1000):
        a = np.clip(t*(q/prior),1e-10,1); a /= a.sum(1,keepdims=True)
        new = (len(p)*a.mean(0)+50*prior)/(len(p)+50)
        delta = np.max(abs(new-q)); q = new
        if delta < 1e-10: break
    assert delta < 1e-10
    a = np.clip(t*(q/prior),1e-10,1); a /= a.sum(1,keepdims=True)
    return a, dict(estimated_prior=q, iterations=it+1, convergence_delta=delta)

def murphy(y, p, model, method):
    details=[]; bins=[]
    for event, yy, pp in [('Y>=1', (y>=1).astype(float), p[:,1:].sum(1)),
                           ('Y=2', (y==2).astype(float), p[:,2])]:
        b=np.minimum((pp*10).astype(int),9); mu=yy.mean()
        rel=res=var=cov=0.; coarse=np.empty(len(y))
        for k in range(10):
            m=b==k
            if not m.any(): continue
            w=m.mean(); pm=pp[m].mean(); ym=yy[m].mean(); coarse[m]=pm
            v=np.mean((pp[m]-pm)**2); co=np.mean((pp[m]-pm)*(yy[m]-ym))
            rel+=w*(pm-ym)**2; res+=w*(ym-mu)**2; var+=w*v; cov+=w*co
            bins.append(dict(model=model,method=method,event=event,bin=k,n=int(m.sum()),
                             mean_prediction=pm,event_rate=ym,within_variance=v,within_covariance=co))
        unc=mu*(1-mu); bs=np.mean((pp-yy)**2); binned=np.mean((coarse-yy)**2)
        correction=var-2*cov
        # Adjusted resolution is algebraic, not the standard nonnegative Murphy resolution.
        adjusted_resolution=res-correction
        assert abs(rel-res+unc-binned)<1e-12
        assert abs(rel-adjusted_resolution+unc-bs)<1e-12
        details.append(dict(reliability_10bin=rel,resolution_10bin=res,uncertainty=unc,
                            within_forecast_variance=var,within_forecast_outcome_covariance=cov,
                            binning_correction=correction,resolution_exact_adjusted=adjusted_resolution,
                            binned_rps=binned,raw_identity_gap=bs-(rel-res+unc),
                            exact_identity_error=rel-adjusted_resolution+unc-bs))
    result={k:np.mean([d[k] for d in details]) for k in details[0]}
    assert abs(result['reliability_10bin']-result['resolution_exact_adjusted']+result['uncertainty']-loss(y,p).mean())<1e-12
    return result,bins

def table(d, cols=None):
    if cols is not None: d=d[cols]
    def fmt(v):
        if isinstance(v,(float,np.floating)): return f'{v:.6g}'
        return str(v)
    return '\n'.join(['|'+'|'.join(map(str,d.columns))+'|', '|'+'|'.join(['---']*len(d.columns))+'|']+
                     ['|'+'|'.join(fmt(v) for v in row)+'|' for row in d.itertuples(index=False,name=None)])

def main():
    O.mkdir(exist_ok=True)
    D=FROZEN_DATA; repo=REPO_ROOT
    meta=read(repo/'models/metadata.json'); prior=np.array(meta['source_prior']); prior/=prior.sum()
    target=read(D/'target_evaluated_predictions.parquet').sort_values(ID)
    ids=target[ID].to_numpy(); y=target.state.to_numpy(int)
    raw={'F0':target[['raw_'+c for c in PC]].to_numpy(float)}
    gate=metrics(y,raw['F0'],ids)
    assert len(y)==264 and abs(gate['rps']-.1709543344885125)<1e-9
    assert [gate[k] for k in ['top10','top20','top40','k50']]==[9,16,27,35]
    print('Frozen baseline passed',flush=True)
    for model in ['F1','F2','F3','F4','F5']:
        raw[model]=align(read(ANALYSES / '03_ablation_circularity' / f'results/target_{model}_predictions.parquet'),ids,y)[PC].to_numpy(float)
    wp1=read(ANALYSES / '01_comparators' / 'results/comparator_predictions_target.parquet')
    mapping={'base':'multinomial_core','two_stage':'legacy_rate_then_count',
             'phenotype_base':'multinomial_phenotype_core','case_count':'case_count','IC025':'ic025'}
    for name,m in mapping.items(): raw[name]=align(wp1[wp1.method==m],ids,y)[PC].to_numpy(float)
    sf=read(D/'source_feature_matrix.parquet').set_index(ID)
    tf=align(read(D/'target_feature_matrix.parquet'),ids,y)
    sy=sf.state.to_numpy(int)
    assert len(sf)==812 and not set(sf.index)&set(ids)
    assert np.max(abs(np.bincount(sy,minlength=3)/len(sy)-prior))<1e-12
    identity=read(ANALYSES / '06_prevalence_age' / 'results/identity_mapping.csv')
    for cohort,f in [('source',sf),('target',tf)]:
        a=identity[identity.cohort==cohort].set_index(ID).loc[f.index]
        assert np.array_equal(a.state,f.state)
        f['log_age']=a.log_age
    age_spec=read(ANALYSES / '06_prevalence_age' / 'scripts/age/spec.json')
    for name,cols in [('base',age_spec['base']),('base_plus_age',age_spec['base']+['log_age'])]:
        fitted=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                             LogisticRegression(C=.3,max_iter=5000,random_state=20260826))
        pp=fitted.fit(sf[cols].to_numpy(),sy).predict_proba(tf[cols].to_numpy())
        if name=='base': assert np.max(abs(pp-raw[name]))<1e-10
        raw[name]=pp
    age_ref=read(ANALYSES / '06_prevalence_age' / 'results/age/age_model_metrics.csv')
    for name in ['base','base_plus_age']:
        expected=age_ref.loc[(age_ref.cohort=='target')&(age_ref.model==name)&(age_ref.metric=='rps'),'estimate'].iloc[0]
        assert abs(loss(y,raw[name]).mean()-expected)<1e-12
    print('All twelve probability models loaded/reproduced',flush=True)
    obs=np.bincount(y,minlength=3)/len(y)
    preds={}; rows=[]; binrows=[]; emdiag={}; drugrows=[]
    for name,p in raw.items():
        assert np.isfinite(p).all() and (p>=0).all() and np.max(abs(p.sum(1)-1))<1e-12
        ep,diag=em(p,prior,meta['temperature']); ep1,diag1=em(p,prior,1.)
        oracle=p*(obs/prior);oracle/=oracle.sum(1,keepdims=True)
        preds[name]={'raw':p,'EM_WP5':ep,'EM_T1':ep1,'oracle_prior':oracle}
        emdiag[name]={'EM_WP5':diag,'EM_T1':diag1}
        for method,pp in preds[name].items():
            dec,bb=murphy(y,pp,name,method); binrows.extend(bb)
            rows.append(dict(model=name,method=method,**metrics(y,pp,ids),**dec))
            for i in range(len(y)):
                drugrows.append(dict(model=name,method=method,**{ID:ids[i]},state=y[i],
                                     **{f'p{k}':pp[i,k] for k in range(3)},rps_loss=loss(y,pp)[i]))
    emgap=np.max(abs(preds['F0']['EM_WP5']-target[['label_shift_'+c for c in PC]].to_numpy()))
    assert emgap<1e-12
    results=pd.DataFrame(rows);results.to_csv(O/'rps_em_and_murphy.csv',index=False)
    pd.DataFrame(binrows).to_csv(O/'murphy_bin_details.csv',index=False)
    pd.DataFrame(drugrows).to_csv(O/'all_predictions.csv',index=False)
    rng=np.random.default_rng(SEED)
    ix=np.column_stack([rng.choice(np.flatnonzero(y==k),(2000,sum(y==k))) for k in range(3)])
    paired=[]
    for method in ['EM_WP5','EM_T1','oracle_prior','raw']:
        for name in ['base_plus_age','F1','F2','two_stage','base','case_count']:
            d=loss(y,preds['F0'][method])-loss(y,preds[name][method]);point=d.mean()
            draws=d[ix].mean(1);lo,hi=np.quantile(draws,[.025,.975])
            # Null-centered bootstrap: retain within-state sampling, center at observed delta.
            pv=(1+sum(abs(draws-point)>=abs(point)))/(len(draws)+1)
            r=dict(method=method,comparison='F0_minus_'+name,delta_rps=point,ci_low=lo,ci_high=hi,
                   p_two_sided_centered_bootstrap=pv,replicates=2000,seed=SEED)
            for k in ['conditional_auroc','conditional_auprc','top10','top20','top40','k50']:
                a=results[(results.model=='F0')&(results.method==method)].iloc[0][k]
                b=results[(results.model==name)&(results.method==method)].iloc[0][k]
                r.update({k+'_F0':a,k+'_comparator':b,'delta_'+k:a-b})
            paired.append(r)
    paired=pd.DataFrame(paired);paired.to_csv(O/'em_paired_diffs.csv',index=False)
    print('EM, oracle, decomposition identities and paired bootstrap passed',flush=True)

    feature='recent12_total_zshift'
    wp7=read(ANALYSES / '07_explanation_selection' / 'results/remdesivir_shap.csv')
    ref=wp7[wp7.feature==feature].iloc[0];remid=ref[ID]
    assert abs(ref.target_percentile-99.62121212121212)<1e-10
    sh=read(D/'target_frozen_tree_shap.parquet')
    fs=read(ANALYSES / '03_ablation_circularity' / 'results/ablation_feature_sets.json')
    dynamic=fs['F3']['removed']; assert len(dynamic)==94
    s=sh.pivot(index=ID,columns='feature',values='shap_state_2_logit').loc[ids]
    vals=sh.pivot(index=ID,columns='feature',values='feature_value').loc[ids]
    assert s.shape==(264,196) and set(s.columns)==set(meta['feature_columns'])
    assert np.allclose(vals[feature],tf[feature],rtol=0,atol=1e-12)
    percent=tf[feature].rank(pct=True,method='average')*100
    assert abs(percent.loc[remid]-ref.target_percentile)<1e-10
    assert abs(s.loc[remid,feature]-ref.shap_state_2_logit)<1e-12
    burst_rank=ranks(tf[feature].to_numpy(float),ids); top=burst_rank<=15
    assert top[np.flatnonzero(ids==remid)[0]]
    absdyn=s[dynamic].abs().sum(axis=1).to_numpy(); abstotal=s.abs().sum(axis=1).to_numpy()
    signed=s[dynamic].sum(axis=1).to_numpy();share=absdyn/abstotal
    burst=pd.DataFrame({ID:ids,'compound_names':tf.compound_names.to_numpy(),'state':y,
                        'burst_feature':feature,'burst_value':tf[feature].to_numpy(),'burst_percentile':percent.to_numpy(),
                        'burst_rank':burst_rank,'top15':top,'dynamic_abs_shap_sum':absdyn,
                        'all_abs_shap_sum':abstotal,'dynamic_abs_shap_share':share,'dynamic_state2_net_shap':signed,
                        'F0_rank':ranks(raw['F0'][:,2],ids),'F3_rank':ranks(raw['F3'][:,2],ids),
                        'F0_p2':raw['F0'][:,2],'F3_p2':raw['F3'][:,2]})
    burst['F3_minus_F0_rank']=burst.F3_rank-burst.F0_rank
    burst.sort_values('burst_rank').to_csv(O/'burst_shap_analysis.csv',index=False)
    groups=[];tests=[]
    for label,mask in [('top15',top),('rest249',~top)]:
        groups.append(dict(group=label,n=int(mask.sum()),state2_n=int(sum(y[mask]==2)),
                           dynamic_abs_share_pooled=absdyn[mask].sum()/abstotal[mask].sum(),
                           dynamic_abs_share_drug_mean=share[mask].mean(),dynamic_abs_share_drug_median=np.median(share[mask]),
                           dynamic_abs_sum_mean=absdyn[mask].mean(),
                           dynamic_net_mean=signed[mask].mean(),dynamic_net_median=np.median(signed[mask]),
                           dynamic_net_negative_n=int(sum(signed[mask]<0))))
    for name,v in [('dynamic_abs_shap_share',share),('dynamic_state2_net_shap',signed),('dynamic_abs_shap_sum',absdyn)]:
        test=mannwhitneyu(v[top],v[~top],alternative='two-sided',method='asymptotic')
        tests.append(dict(metric=name,U=test.statistic,p_two_sided=test.pvalue,
                          rank_biserial_top15_minus_rest=2*test.statistic/(15*249)-1))
    pd.DataFrame(groups).to_csv(O/'burst_group_summary.csv',index=False)
    pd.DataFrame(tests).to_csv(O/'burst_group_tests.csv',index=False)
    state2=burst[top&(y==2)].sort_values('burst_rank')
    state2.to_csv(O/'burst_top15_state2.csv',index=False)
    decomp_diffs=[]
    for method in ['raw','EM_WP5','EM_T1','oracle_prior']:
        f=results[(results.model=='F0')&(results.method==method)].iloc[0]
        for name in ['base_plus_age','F1','F2']:
            b=results[(results.model==name)&(results.method==method)].iloc[0]
            rr=dict(method=method,comparison='F0_minus_'+name,delta_rps=f.rps-b.rps,
                    delta_reliability=f.reliability_10bin-b.reliability_10bin,
                    minus_delta_resolution=-(f.resolution_10bin-b.resolution_10bin),
                    delta_binning_correction=f.binning_correction-b.binning_correction)
            assert abs(rr['delta_rps']-sum(rr[k] for k in ['delta_reliability','minus_delta_resolution','delta_binning_correction']))<1e-12
            decomp_diffs.append(rr)
    decomp_diffs=pd.DataFrame(decomp_diffs)
    decomp_diffs.to_csv(O/'decomposition_paired_components.csv',index=False)
    summary=dict(baseline=gate,source_counts=np.bincount(sy),target_counts=np.bincount(y),source_prior=prior,
                 target_prior=obs,temperature_common=meta['temperature'],em_checkpoint_max_gap=emgap,
                 em_diagnostics=emdiag,models=list(raw),bootstrap=dict(n=2000,seed=SEED,strata='observed 0/1/2',
                 fitted_probabilities_fixed=True,p='two-sided null-centered bootstrap with +1 correction; unadjusted'),
                 murphy=dict(max_exact_identity_error=results.exact_identity_error.abs().max(),
                 max_standard_10bin_raw_identity_gap=results.raw_identity_gap.abs().max(),
                 caveat='Standard 10-bin REL-RES+UNC equals bin-mean forecast score, not continuous raw RPS. Exact adjusted resolution = RES - within_variance + 2 within_covariance.'),
                 burst_feature=feature,remdesivir_reference=ref.to_dict(),burst_groups=groups,burst_tests=tests,
                 model_prediction_count=len(drugrows),python=sys.version,
                 packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyarrow']})
    summary['inputs_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(INPUTS)}
    summary['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    savej(O/'summary.json',summary)
if __name__=='__main__': main()
