"""Run WP5; writes exclusively under its own work-package directory."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "05_external_calibration"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")

import json, hashlib, platform, sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from scipy.optimize import minimize, brentq
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score

WP=MODULE
SPEC=json.loads((CONFIG).read_text(encoding='utf-8'))
REPO=REPO_ROOT; DATA=REPO/'data/modeling_outputs'
OLD=REPO/'data/external_outputs'
OUT=RESULTS; OUT.mkdir(exist_ok=True)
ID='analysis_active_moiety_id'; SEED=SPEC['seed']; INPUTS=set()

def read(path):
    INPUTS.add(Path(path)); return pd.read_parquet(path) if str(path).endswith('.parquet') else pd.read_csv(path)

def probs(d,prefix='raw'):
    return d[[f'{prefix}_probability_state_{i}' for i in range(3)]].to_numpy(float)

def ece(y,p):
    bins=np.minimum((p*10).astype(int),9)
    return sum(np.mean(bins==b)*abs(np.mean(y[bins==b]-p[bins==b])) for b in range(10) if np.any(bins==b))

def calibration(y,p):
    a=p[:,1:].sum(1); m=y>=1; b=p[m,2]/a[m]; ya=m.astype(int); yb=(y[m]==2).astype(int)
    return dict(rps=np.mean((np.cumsum(p,axis=1)[:,:2]-(y[:,None]<=np.arange(2)))**2),any_ece=ece(ya,a),conditional_ece=ece(yb,b),any_brier=np.mean((ya-a)**2),conditional_brier=np.mean((yb-b)**2),multiclass_brier=np.mean(np.sum((np.eye(3)[y]-p)**2,axis=1)))

def review(y,s,ids):
    order=np.lexsort((np.asarray(ids,str),-np.asarray(s,float))); hits=np.cumsum(y[order]==2); pos=sum(y==2)
    r={}
    for k in [10,20,40]:
        h=hits[min(k,len(y))-1];r.update({f'top{k}_hits':float(h),f'top{k}_precision':h/min(k,len(y)),f'top{k}_recall':h/pos})
    r['k50']=float(np.flatnonzero(hits>=np.ceil(pos/2))[0]+1);r['work_reduction']=1-r['k50']/len(y)
    return r

def stratified(y,rng):
    return np.concatenate([rng.choice(g,len(g),replace=True) for v in np.unique(y) if len(g:=np.flatnonzero(y==v))])

def disc(y,s):
    # Exact grouped-score ROC trapezoids and AP, including ties.
    order=np.argsort(-s,kind='stable'); yy=y[order]; ss=s[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)),len(y)-1]
    tp=np.cumsum(yy)[ends];fp=ends+1-tp
    tpr=np.r_[0,tp/sum(y)];fpr=np.r_[0,fp/sum(y==0)]
    auc=np.sum(np.diff(fpr)*(tpr[:-1]+tpr[1:])/2)
    ap=np.sum(np.diff(np.r_[0,tp])/sum(y)*tp/(ends+1))
    return np.array([auc,ap])

def delong(y,s,t):
    # U-statistic placement covariance; ties contribute one half.
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    placements=[]; auc=[]
    for score in [s,t]:
        delta=score[pos,None]-score[neg][None,:]
        h=(delta>0)+0.5*(delta==0); placements.append((h.mean(1),h.mean(0)));auc.append(h.mean())
    vp=np.stack([x[0] for x in placements]);vn=np.stack([x[1] for x in placements])
    cov=np.cov(vp,ddof=1)/len(pos)+np.cov(vn,ddof=1)/len(neg)
    var=float(cov[0,0]+cov[1,1]-2*cov[0,1]);diff=auc[0]-auc[1]
    return float(2*norm.sf(abs(diff)/np.sqrt(var))) if var>0 else (1.0 if diff==0 else 0.0)

def interval(a): return np.quantile(a,[.025,.975],axis=0)

def baseline(d):
    y=d.state.to_numpy(int);p=probs(d);pv=read(DATA/'pv_univariate_target_predictions.parquet')
    count=pv[pv.feature.eq('log_observed_dili')].set_index(ID).loc[d[ID]]
    ic=pv[pv.feature.eq('ic025')].set_index(ID).loc[d[ID]]
    checks={'n':len(d),'state_counts':d.state.value_counts().sort_index().to_dict(),'rps':calibration(y,p)['rps']}
    for name,s in [('model',p[:,2]),('case_count',count.probability_state_2.to_numpy()),('ic025',ic.probability_state_2.to_numpy())]: checks[name]=review(y,s,d[ID])
    assert abs(checks['rps']-SPEC['baseline']['rps'])<1e-9
    assert [checks['model'][f'top{k}_hits'] for k in [10,20,40]]==[9,16,27] and checks['model']['k50']==35
    assert checks['case_count']['top40_hits']==25 and checks['case_count']['k50']==37
    assert checks['ic025']['top40_hits']==12 and checks['ic025']['k50']==82
    # Replay native saved-model inference, without executing repository modules.
    from catboost import CatBoostClassifier
    meta=json.loads((REPO/'models/metadata.json').read_text());INPUTS.add(REPO/'models/metadata.json')
    target=read(DATA/'target_feature_matrix.parquet').set_index(ID).loc[d[ID]]
    pp=[]
    for i in range(1,6):
        f=REPO/f'models/source_model_{i}.cbm';INPUTS.add(f); model=CatBoostClassifier();model.load_model(str(f));pp.append(model.predict_proba(target[meta['feature_columns']].to_numpy(float)))
    checks['native_model_max_gap']=float(np.max(np.abs(np.mean(pp,axis=0)-p)));assert checks['native_model_max_gap']<1e-12
    checks['all_pass']=True
    (OUT/'baseline_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    return meta

def external():
    rows=[]; diffs=[]; cover=[]
    defs=[('LiverTox','external_livertox_264','external_264/livertox_264_drug_level.csv',['ic025','log_observed_dili','raw_dili_log_rate','log_total_cases']),('Canada','external_canada_264','canada_264/drug_level_results.csv',['suspect_hepatic_count','suspect_hepatic_proportion','suspect_total_report_count','fusion_model_canada_count']),('JADER','external_jader_jan_mapped','jader_264/jader_264_drug_summary.csv',['jader_suspect_narrow_hepatic_reports','jader_suspect_narrow_hepatic_proportion','jader_suspect_reports','fusion_model_jader_count']),('Australia','external_australia_mapped','external_264/australia_264_drug_level.csv',['australia_suspect_hepatobiliary_cases','fusion_model_australia_cases'])]
    for source,file,orig,comps in defs:
        d=read(DATA/(file+'.parquet')).sort_values(ID).reset_index(drop=True); original=read(OLD/orig)
        assert original[ID].is_unique and d[ID].is_unique
        # v1 files supply external labels/counts only; use v2 rebuilt FAERS benchmarks.
        shared=['external_state','livertox_grade'] if source=='LiverTox' else [c for c in comps if c in original]
        for c in shared:
            pd.testing.assert_series_equal(d.set_index(ID)[c],original.set_index(ID).loc[d[ID],c],check_names=False,check_dtype=False)
        for c in comps:
            assert np.isfinite(d[c].to_numpy(float)).all(),(source,c)
        y=d['external_state' if source=='LiverTox' else 'state'].to_numpy(int);p=probs(d)
        cover.append(dict(source=source,n=len(d),state0=int(sum(y==0)),state1=int(sum(y==1)),state2=int(sum(y==2)),original_evidence_checked=shared))
        tasks=['any','established_given_any'] if source=='LiverTox' else ['established_given_any_p2']
        for task in tasks:
            mask=np.ones(len(y),bool) if task=='any' else y>=1
            labels=(y[mask]>=1).astype(int) if task=='any' else (y[mask]==2).astype(int)
            model=p[:,1:].sum(1) if task=='any' else (p[:,2]/p[:,1:].sum(1) if source=='LiverTox' else p[:,2])
            scores={'model':model[mask],**{c:d[c].to_numpy(float)[mask] for c in comps}}
            rng=np.random.default_rng(SEED); draws={c:[] for c in scores}; states=y[mask]
            for _ in range(SPEC['bootstrap']['discrimination_replicates']):
                ix=stratified(states,rng)
                for c,s in scores.items():draws[c].append(disc(labels[ix],s[ix]))
            for c,s in scores.items():
                point=disc(labels,s);ci=interval(draws[c])
                for j,m in enumerate(['auroc','auprc']):rows.append(dict(source=source,task=task,score=c,n=len(labels),positive_n=int(labels.sum()),metric=m,estimate=point[j],ci_low=ci[0,j],ci_high=ci[1,j],replicates=2000))
            for c in comps:
                point=disc(labels,scores['model'])-disc(labels,scores[c]);ci=interval(np.array(draws['model'])-draws[c])
                for j,m in enumerate(['auroc','auprc']):diffs.append(dict(source=source,task=task,comparator=c,metric=m,direction='model minus comparator',estimate=point[j],ci_low=ci[0,j],ci_high=ci[1,j],replicates=2000,delong_p=delong(labels,scores['model'],scores[c]) if j==0 else np.nan))
        # Ranking always includes all covered drugs; LiverTox uses its own categories.
        scores={'model_p2':p[:,2],**{c:d[c].to_numpy(float) for c in comps}}
        rng=np.random.default_rng(SEED);draws={c:[] for c in scores}
        for _ in range(SPEC['bootstrap']['review_replicates']):
            ix=stratified(y,rng)
            for c,s in scores.items():draws[c].append(list(review(y[ix],s[ix],d[ID].to_numpy()[ix]).values()))
        for c,s in scores.items():
            point=review(y,s,d[ID]);ci=interval(draws[c])
            for j,(m,v) in enumerate(point.items()):rows.append(dict(source=source,task='full_coverage_review',score=c,n=len(y),positive_n=int(sum(y==2)),metric=m,estimate=v,ci_low=ci[0,j],ci_high=ci[1,j],replicates=5000))
        for c in comps:
            point=np.array(list(review(y,p[:,2],d[ID]).values()))-list(review(y,scores[c],d[ID]).values());ci=interval(np.array(draws['model_p2'])-draws[c])
            for j,m in enumerate(review(y,p[:,2],d[ID])):diffs.append(dict(source=source,task='full_coverage_review',comparator=c,metric=m,direction='model minus comparator',estimate=point[j],ci_low=ci[0,j],ci_high=ci[1,j],replicates=5000,delong_p=np.nan))
        print('external complete',source,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'external_metrics_ci.csv',index=False);pd.DataFrame(diffs).to_csv(OUT/'external_paired_differences.csv',index=False)
    (OUT/'external_coverage.json').write_text(json.dumps(cover,indent=2),encoding='utf-8')

def em_review(d,meta):
    y=d.state.to_numpy(int);p=probs(d); prior=np.array(meta['source_prior']);prior/=sum(prior)
    temp=softmax(np.log(np.clip(p,1e-10,1))/meta['temperature'],axis=1);q=prior.copy()
    for iteration in range(1000):
        a=np.clip(temp*(q/prior),1e-10,1);a/=a.sum(1,keepdims=True);new=(len(p)*a.mean(0)+50*prior)/(len(p)+50)
        if max(abs(new-q))<1e-10:q=new;break
        q=new
    a=np.clip(temp*(q/prior),1e-10,1);a/=a.sum(1,keepdims=True)
    assert np.max(abs(a-probs(d,'label_shift')))<1e-10
    assert np.max(abs(temp-probs(d,'temperature')))<1e-12
    rows=[]
    arrays={'raw':p,'temperature':temp,'em':a}; draws={c:[] for c in arrays};rng=np.random.default_rng(SEED)
    for _ in range(2000):
        ix=stratified(y,rng)
        for c,arr in arrays.items():draws[c].append(list(calibration(y[ix],arr[ix]).values()))
    rdraw={c:[] for c in arrays};rng=np.random.default_rng(SEED)
    for _ in range(5000):
        ix=stratified(y,rng)
        for c,arr in arrays.items():rdraw[c].append(list(review(y[ix],arr[ix,2],d[ID].to_numpy()[ix]).values()))
    for c,arr in arrays.items():
        for point,draw,b in [(calibration(y,arr),draws[c],2000),(review(y,arr[:,2],d[ID]),rdraw[c],5000)]:
            ci=interval(draw)
            for j,(m,v) in enumerate(point.items()):rows.append(dict(method=c,metric=m,estimate=v,ci_low=ci[0,j],ci_high=ci[1,j],replicates=b))
    pd.DataFrame(rows).to_csv(OUT/'em_adjusted_review.csv',index=False)
    emd=d[[ID,'state']].copy()
    for i in range(3):emd[f'em_p{i}']=a[:,i]
    emd.to_csv(OUT/'em_predictions.csv',index=False)
    (OUT/'em_verification.json').write_text(json.dumps(dict(estimated_prior=q.tolist(),iterations=iteration+1,checkpoint_max_gap=float(np.max(abs(a-probs(d,'label_shift')))),observed_prior=np.bincount(y,minlength=3).tolist(),mean_raw=p.mean(0).tolist()),indent=2),encoding='utf-8')

def fit_stage(y,x,xt,method):
    if len(np.unique(y))<2:
        return np.full(len(xt),(sum(y)+.5)/(len(y)+1)),dict(fallback=1,boundary=0,success=True,intercept=np.nan,slope=np.nan)
    def obj(theta):
        z=theta[0]+(x if method=='intercept' else theta[1]*x);r=expit(z)-y
        return np.sum(np.logaddexp(0,z)-y*z),np.array([r.sum()] if method=='intercept' else [r.sum(),r@x])
    if method=='intercept':
        score=lambda v:float(np.sum(expit(v+x)-y))
        theta=np.array([brentq(score,-30,30,xtol=1e-12)]) if score(-30)*score(30)<0 else np.array([-30. if score(-30)>=0 else 30.])
        success=True
    else:
        res=minimize(obj,np.array([0.,1.]),jac=True,method='L-BFGS-B',bounds=[(-30,30)]*2,options={'maxiter':1000,'ftol':1e-10,'gtol':1e-6})
        if not res.success:
            res=minimize(obj,res.x,jac=True,method='SLSQP',bounds=[(-30,30)]*2,options={'maxiter':1000,'ftol':1e-10})
        theta=res.x;success=bool(res.success)
    return expit(theta[0]+(xt if method=='intercept' else theta[1]*xt)),dict(fallback=0,boundary=int(np.any(abs(theta)>29.99)),success=success,intercept=float(theta[0]),slope=1. if method=='intercept' else float(theta[1]))

def simulation(d):
    y=d.state.to_numpy(int);p=probs(d);a=p[:,1:].sum(1);b=p[:,2]/a
    xa=logit(np.clip(a,1e-8,1-1e-8));xb=logit(np.clip(b,1e-8,1-1e-8));rows=[]; fits=[];splits=[]
    for n in SPEC['recalibration']['budgets']:
        rng=np.random.default_rng(SEED)
        for rep in range(500):
            perm=rng.permutation(len(y));tr=perm[:n];te=perm[n:];cond=tr[y[tr]>=1]
            assert not set(tr)&set(te)
            splits.append(dict(n=n,repeat=rep,calibration_ids='|'.join(d[ID].iloc[tr]),test_ids='|'.join(d[ID].iloc[te])))
            raw=calibration(y[te],p[te])
            for method in ['raw','intercept','platt']:
                if method=='raw':m=raw
                else:
                    aa,fa=fit_stage((y[tr]>=1).astype(int),xa[tr],xa[te],method)
                    bb,fb=fit_stage((y[cond]==2).astype(int),xb[cond],xb[te],method)
                    pp=np.column_stack([1-aa,aa*(1-bb),aa*bb]);m=calibration(y[te],pp)
                    for stage,fit in [('any',fa),('conditional',fb)]:fits.append(dict(n=n,repeat=rep,method=method,stage=stage,stage_n=len(tr) if stage=='any' else len(cond),**fit))
                for metric,val in m.items():rows.append(dict(n=n,repeat=rep,method=method,metric=metric,value=val,delta_vs_raw=val-raw[metric],test_n=len(te),calibration_any_n=len(cond),calibration_state2_n=int(sum(y[tr]==2))))
        print('simulation complete',n,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'recalibration_simulation_draws.csv',index=False)
    pd.DataFrame(fits).to_csv(OUT/'recalibration_fit_diagnostics.csv',index=False);pd.DataFrame(splits).to_csv(OUT/'recalibration_splits.csv',index=False)
    summary=[]
    for (n,method,metric),g in frame.groupby(['n','method','metric']):
        lo,hi=interval(g.value);dl,dh=interval(g.delta_vs_raw)
        summary.append(dict(n=n,method=method,metric=metric,repeats=len(g),mean=g.value.mean(),median=g.value.median(),interval_low=lo,interval_high=hi,mean_delta_vs_raw=g.delta_vs_raw.mean(),delta_low=dl,delta_high=dh,proportion_improved=(g.delta_vs_raw<0).mean()))
    pd.DataFrame(summary).to_csv(OUT/'recalibration_simulation.csv',index=False)

def main():
    d=read(DATA/'target_evaluated_predictions.parquet');meta=baseline(d);print('baseline passed',flush=True)
    external();em_review(d,meta);print('EM complete',flush=True);simulation(d)
    manifest=[]
    for f in sorted(INPUTS):manifest.append(dict(path=str(f),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    (OUT/'input_manifest.json').write_text(json.dumps(dict(inputs=manifest,python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,spec_sha256=hashlib.sha256((CONFIG).read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print('WP5 computations complete',flush=True)

if __name__=='__main__':main()
