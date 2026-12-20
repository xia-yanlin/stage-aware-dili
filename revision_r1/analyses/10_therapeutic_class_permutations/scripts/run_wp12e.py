"""Offline analysis; run with the specified revision Python and -B. No model retraining."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "10_therapeutic_class_permutations"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")
FROZEN_DATA = REPO_ROOT / "data/modeling_outputs"

import sys, json, hashlib, importlib.util, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from scipy.optimize import minimize, root_scalar, linprog

W=MODULE; O=RESULTS; R=W.parent.parent
ID='analysis_active_moiety_id'; B=5000; SEED=20261201
A=ANALYSES / '10_therapeutic_class_permutations'; J=json.loads((MODULE/'results/mapping/atc_sources_summary.json').read_text(encoding='utf-8'))
D=FROZEN_DATA
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
    y=np.asarray(y,bool); n=y.sum(); m=len(y)-n
    return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*m) if n*m else np.nan
def ap(y,s):
    if not np.any(y) or np.all(y): return np.nan
    ix=np.argsort(-s,kind='stable'); z=y[ix]; ends=np.r_[np.flatnonzero(np.diff(s[ix])),len(s)-1]
    tp=z.cumsum()[ends]; return np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/z.sum()
def review(y,s):
    n=len(y); z=(y[np.argsort(-s,kind='stable')]==2).cumsum(); n2=sum(y==2); k=int(np.ceil(.2*n))
    out={'top20pct_hits':float(z[k-1]),'top20pct_precision':z[k-1]/k,'ef20pct':z[k-1]/k/(n2/n) if n2 else np.nan,'k50':float(np.searchsorted(z,np.ceil(n2/2))+1) if n2 else np.nan}
    out['k50_fraction']=out['k50']/n
    if n>=20: out['top10_hits']=float(z[9])
    return out
def global_metrics(y,p):
    z=(y[np.argsort(-p[:,2],kind='stable')]==2).cumsum(); keep=y>=1
    return dict(rps=float(np.mean((p.cumsum(1)[:,:2]-(y[:,None]<=np.arange(2)))**2)),any_auc=float(auc(keep,p[:,1:].sum(1))),conditional_auc=float(auc(y[keep]==2,p[keep,2]/p[keep,1:].sum(1))),top40=float(z[min(40,len(y))-1]),top20=float(z[min(20,len(y))-1]),k50=review(y,p[:,2])['k50'])

def prepare():
    # Import only audit definitions; -B prevents writes to its protected directory.
    sp=importlib.util.spec_from_file_location('audit_readonly',MODULE/'scripts/mapping/audit_atc_sources.py'); a=importlib.util.module_from_spec(sp); sp.loader.exec_module(a)
    tokens=set(J['static_audit']['salt_suffixes'])
    def base(n):
        w=n.split()
        while len(w)>1 and w[-1] in tokens:w.pop()
        return ' '.join(w)
    bases=defaultdict(set); struct=defaultdict(set); bag=defaultdict(set)
    for name,v in a.owners.items():
        if name:bases[base(name)].update(v)
    orth=a.one('livertox_orthogonal_benchmark.parquet'); master=a.one('master_list.parquet')
    for r in pd.read_parquet(orth,columns=['livertox_source_record_ids','full_parent_variants']).itertuples():
        for k in a.parts(r.livertox_source_record_ids):
            for key in a.parts(r.full_parent_variants):struct[k].update(a.keys[a.norm(key)])
    for r in pd.read_parquet(master,columns=['ingredient','source_record_id','primary_classification']).itertuples():
        name=a.norm(r.ingredient); strict=a.owners[name]|a.ltid[str(r.source_record_id)]|struct[str(r.source_record_id)]
        i=a.unique(strict if strict else bases[base(name)])
        if i and a.norm(r.primary_classification):bag[i].add(a.norm(r.primary_classification))
    lt={i:a.unique(v) for i,v in bag.items() if a.unique(v)}
    f=pd.DataFrame.from_dict(J['frozen_drugs'],orient='index').rename_axis(ID).reset_index().rename(columns={'group':'cohort'})
    fp=J['faers']['per_drug']['cutoff_with_salt_fallback']
    f['LiverTox_fine']=f[ID].map(lt).fillna('Unmapped')
    f['top_indi_pt']=f[ID].map(lambda i:fp[i][0]); f['FAERS_SOC_fine']=f[ID].map(lambda i:fp[i][4] or 'Unmapped')
    rules={}; freq={}
    for col,k in [('LiverTox_fine',4),('FAERS_SOC_fine',3)]:
        vc=f.loc[(f.cohort=='source')&(f[col]!='Unmapped'),col].value_counts()
        counts=sorted(vc.items(),key=lambda v:(-v[1],v[0])); freq[col]=dict(counts); top=[x[0] for x in counts[:k]]; rules[col]=top
        other='Other_mapped' if col.startswith('Liver') else 'Other_mapped_SOC'
        f[col.replace('_fine','_class')]=f[col].map(lambda v:v if v in top or v=='Unmapped' else other)
    f['LiverTox_binary']=f.LiverTox_fine.map(lambda v:'Antineoplastic' if v=='ANTINEOPLASTIC' else ('Unmapped' if v=='Unmapped' else 'Non-antineoplastic (mapped)'))
    top3=rules['LiverTox_fine'][:3]
    f['LiverTox_class5']=f.LiverTox_fine.map(lambda v:v if v in top3 or v=='Unmapped' else 'Other_mapped')
    era=pd.read_csv(ANALYSES / '06_prevalence_age' / 'results/identity_mapping.csv')
    f=f.merge(era[[ID,'first_approval_year','era']],on=ID,validate='one_to_one')
    for cohort,n,lt_n,soc_n in [('source',812,674,740),('target',264,208,246)]:
        q=f[f.cohort==cohort]; assert len(q)==n and q[ID].is_unique
        assert sum(q.LiverTox_fine!='Unmapped')==lt_n and sum(q.FAERS_SOC_fine!='Unmapped')==soc_n
    paths=[MODULE/'results/mapping/atc_sources_summary.json',MODULE/'scripts/mapping/audit_atc_sources.py',master,orth,D/'target_evaluated_predictions.parquet',D/'source_feature_matrix.parquet',ANALYSES / '06_prevalence_age' / 'results/identity_mapping.csv']
    spec=dict(seed=SEED,bootstrap=B,permutations=B,group_selection='Development drug counts only; lexical ties. Top4 LiverTox yields SIX groups to retain rank4 Antineoplastic; Top3 SOC yields FIVE. Also binary mapped contrast.',development_counts=freq,retained=rules,era_reference='≤2010',era_levels=['≤2010','2011–2015','≥2016'],score='F0 raw p2 for review and conditional regression; p2/(p1+p2) for conditional discrimination; p1+p2 for any discrimination and any regression logit',bootstrap_rule='Within each stratum resample drugs independently within State 0/1/2, paired across all methods; percentile 95% CI. Stable original ID order breaks score ties; bootstrap copies sorted by original index.',small_sample='Conditional discrimination CI and DeLong only if n1,n2>=5; any CI if both outcomes present. DeLong only for AUROC, never AUPRC.',permutation_rule='Fine original classes, no spelling harmonization; shuffle entire probability rows within mapped classes. Unmapped rows fixed in full-cohort test; mapped-only sensitivity. Empirical one-sided plus-one p; lower better for RPS/K50.',prior='Development empirical 3-state proportions per original fine class including Unmapped; unseen target class uses overall development proportions. No target labels for prior.',regression='Target association assessment only; complete known-era cases. MLE plus L2 lambda=0.5 on slopes (continuous predictors standardized within analysis sample, dummy predictors unscaled; intercept unpenalized). L2 profile penalized-likelihood 95% intervals; diagnostic separation via linear programming. MLE coefficients unreliable under separation flagged; no finite MLE claimed.',gate=dict(n=264,rps=.1709543344885125,tolerance=1e-9,top=[9,16,27],k50=35,dated=263),inputs={p.name:digest(p) for p in paths})
    spec['five_group_sensitivity']='LiverTox_class5: development Top3 CNS, ANTIMICROBIAL, CARDIOVASCULAR + Other_mapped + Unmapped; Antineoplastic enters Other here, retained independently in main six-group and binary analyses.'
    dump(CONFIG,spec)
    f.sort_values(['cohort',ID]).to_csv(O/'drug_class_assignments.csv',index=False)
    t=pd.read_parquet(D/'target_evaluated_predictions.parquet').sort_values(ID); p=t[[f'raw_probability_state_{c}' for c in range(3)]].to_numpy(); y=t.state.to_numpy()
    m=global_metrics(y,p); hits=(y[np.argsort(-p[:,2],kind='stable')]==2).cumsum(); tops=hits[np.array([10,20,40])-1].tolist()
    check=dict(n=len(t),rps=m['rps'],top=tops,k50=m['k50'],dated=int(f.loc[f.cohort=='target','first_approval_year'].notna().sum()),state_counts=np.bincount(y).tolist())
    assert set(t[ID])==set(f.loc[f.cohort=='target',ID]) and not f.isna().any().drop(['first_approval_year']).any()
    check['passed']=bool(len(t)==264 and abs(m['rps']-.1709543344885125)<1e-9 and tops==[9,16,27] and m['k50']==35 and check['dated']==263)
    dump(O/'reproduction.json',check); assert check['passed']; print(check,flush=True)

def stratified(t,systems=None):
    rows=[]; gen=np.random.default_rng(SEED)
    for system in (systems or ['LiverTox_class','LiverTox_binary','FAERS_SOC_class','LiverTox_class5']):
      if system=='LiverTox_class5':gen=np.random.default_rng(SEED)
      for group,g in t.groupby(system,sort=True):
        if system=='LiverTox_binary' and group=='Unmapped': continue
        y=g.state.to_numpy(); n=len(y); p=g[[f'raw_probability_state_{c}' for c in range(3)]].to_numpy(); counts=np.bincount(y,minlength=3)
        scores={'F0':(p[:,2],p[:,1:].sum(1),p[:,2]/p[:,1:].sum(1)),'case_count':(g.log_observed_dili.to_numpy(),)*3,'IC025':(g.ic025.to_numpy(),)*3}
        def calc(idx,ss):
            yy=y[idx]; keep=yy>=1; s,anys,conds=[v[idx] for v in ss]
            return dict(any_auc=auc(keep,anys),conditional_auc=auc(yy[keep]==2,conds[keep]),conditional_auprc=ap(yy[keep]==2,conds[keep]),**review(yy,s))
        points={k:calc(np.arange(n),s) for k,s in scores.items()}; sims={k:[] for k in scores}
        for _ in range(B):
            idx=np.sort(np.concatenate([gen.choice(np.flatnonzero(y==c),counts[c]) for c in range(3)]))
            for method,s in scores.items():sims[method].append(list(calc(idx,s).values()))
        sims={k:np.asarray(v) for k,v in sims.items()}
        for method,point in points.items():
          for j,(metric,val) in enumerate(point.items()):
            ok=np.isfinite(val) and (not metric.startswith('conditional') or min(counts[1:])>=5)
            a=sims[method][:,j]; delta=sims['F0'][:,j]-a
            lo,hi=np.quantile(a,[.025,.975]) if ok else [np.nan]*2
            dlo,dhi=np.quantile(delta,[.025,.975]) if ok else [np.nan]*2
            pv=np.nan
            if metric in ['conditional_auc','any_auc'] and method!='F0':
                pos=y==2 if metric=='conditional_auc' else y>=1; neg=y==1 if metric=='conditional_auc' else y==0; col=2 if metric=='conditional_auc' else 1
                if min(sum(pos),sum(neg))>=5:
                    kernels=[]
                    for m in ['F0',method]:
                        v=scores[m][col]; d=v[pos,None]-v[None,neg]; kernels.append((d>0)+.5*(d==0))
                    d=kernels[0]-kernels[1]; var=d.mean(0).var(ddof=1)/sum(neg)+d.mean(1).var(ddof=1)/sum(pos)
                    pv=2*norm.sf(abs(d.mean())/np.sqrt(var)) if var>0 else (1. if d.mean()==0 else 0.)
            rows.append(dict(system=system,group=group,n=n,n0=counts[0],n1=counts[1],n2=counts[2],prevalence=counts[2]/n,method=method,metric=metric,estimate=val,lo=lo,hi=hi,F0_minus_method=points['F0'][metric]-val,diff_lo=dlo,diff_hi=dhi,delong_p=pv,B=B,ci_status='reported' if ok else 'undefined_or_small_conditional_sample'))
        print('stratum',system,group,n,flush=True)
    pd.DataFrame(rows).to_csv(O/'stratified_metrics.csv',index=False)

def permutations(t,f):
    rows=[]; raw=[]; prior=[]
    for col in ['LiverTox_fine','FAERS_SOC_fine']:
      src=f[f.cohort=='source']; overall=np.bincount(src.state,minlength=3)/len(src)
      probs={c:np.bincount(g.state,minlength=3)/len(g) for c,g in src.groupby(col)}
      for scope in ['all_unmapped_fixed','mapped_only']:
        g=t if scope.startswith('all') else t[t[col]!='Unmapped']; y=g.state.to_numpy(); p=g[[f'raw_probability_state_{c}' for c in range(3)]].to_numpy(); cats=g[col].to_numpy()
        groups=[np.flatnonzero(cats==c) for c in sorted(set(cats)) if c!='Unmapped']; obs=global_metrics(y,p); gen=np.random.default_rng(SEED); vals=[]
        for b in range(B):
            ix=np.arange(len(g))
            for block in groups:ix[block]=gen.permutation(block)
            vals.append(global_metrics(y,p[ix]))
        sims=pd.DataFrame(vals); raw.append(sims.assign(system=col,scope=scope,draw=np.arange(1,B+1)))
        for metric,observed in obs.items():
            v=sims[metric].to_numpy(); count=int(sum(v<=observed)) if metric in ['rps','k50'] else int(sum(v>=observed))
            rows.append(dict(system=col,scope=scope,n=len(g),mapped=sum(cats!='Unmapped'),fine_mapped_classes=len(groups),metric=metric,observed=observed,null_median=np.median(v),null_lo=np.quantile(v,.025),null_hi=np.quantile(v,.975),extreme_count=count,p=(1+count)/(B+1),B=B))
        pp=np.array([probs.get(c,overall) for c in cats]); prior.append(dict(system=col,scope=scope,n=len(g),unseen_class_drugs=sum(c not in probs for c in cats),**global_metrics(y,pp)))
        print('permutation',col,scope,flush=True)
    pd.DataFrame(rows).to_csv(O/'within_class_permutations.csv',index=False); pd.concat(raw).to_csv(O/'permutation_draws.csv',index=False); pd.DataFrame(prior).to_csv(O/'class_prior_metrics.csv',index=False)

def regressions(t,systems=None):
    rows=[]; diagnostics=[]
    for endpoint in ['conditional','any']:
      g=t[t.first_approval_year.notna() & ((t.state>=1) if endpoint=='conditional' else True)].copy()
      yy=(g.state==2).to_numpy(float) if endpoint=='conditional' else (g.state>=1).to_numpy(float)
      p=g[[f'raw_probability_state_{c}' for c in range(3)]].to_numpy(); g['F0_logit']=logit(np.clip(p[:,2] if endpoint=='conditional' else p[:,1:].sum(1),1e-8,1-1e-8)); g['log1p_cases']=g.log_observed_dili
      for cls in (systems or ['LiverTox_class','FAERS_SOC_class','LiverTox_class5']):
       for model,features in [('M1' if cls.startswith('Liver') else 'M2',['F0_logit']),('M3',['F0_logit','log1p_cases']),('M4_cases',['log1p_cases']),('M4_IC025',['ic025'])]:
        nuisance=pd.get_dummies(pd.DataFrame({'era':pd.Categorical(g.era,categories=['≤2010','2011–2015','≥2016']),'class':pd.Categorical(g[cls],categories=sorted(g[cls].unique()))}),drop_first=True,dtype=float)
        X=np.column_stack([np.ones(len(g)),g[features].to_numpy(),nuisance.to_numpy()]); names=['intercept']+features+nuisance.columns.tolist(); scales=np.ones(X.shape[1]); means=np.zeros(X.shape[1])
        for j in range(1,len(features)+1): means[j]=X[:,j].mean(); scales[j]=X[:,j].std(); X[:,j]=(X[:,j]-means[j])/scales[j]
        assert np.linalg.matrix_rank(X)==X.shape[1]
        signed=X*(2*yy[:,None]-1); lp=linprog(-signed.sum(0),A_ub=-signed,b_ub=np.zeros(len(g)),bounds=[(-1,1)]*X.shape[1],method='highs'); separated=bool(lp.success and -lp.fun>1e-7)
        for method,lam in [('MLE',0.),('L2',.5)]:
          pen=np.r_[0.,np.full(X.shape[1]-1,lam)]
          def fun(b):return np.sum(np.logaddexp(0,X@b)-yy*(X@b))+.5*np.sum(pen*b*b)
          def jac(b):return X.T@(expit(X@b)-yy)+pen*b
          def hess(b):
              pr=expit(X@b);return X.T@((pr*(1-pr))[:,None]*X)+np.diag(pen)
          fit=minimize(fun,np.zeros(X.shape[1]),jac=jac,hess=hess,method='trust-exact',options={'gtol':1e-9,'maxiter':1000}); bh=fit.x; grad=float(np.max(abs(jac(bh)))); stable=grad<1e-6 and not(method=='MLE' and separated)
          cov=np.linalg.pinv(hess(bh)); se=np.sqrt(np.maximum(np.diag(cov),0)); diag=dict(endpoint=endpoint,system=cls,model=model,method=method,n=len(g),events=int(yy.sum()),separation=separated,gradient_max=grad,hessian_condition=float(np.linalg.cond(hess(bh))),stable=stable,reference_class=sorted(g[cls].unique())[0]); diagnostics.append(diag)
          for j,name in enumerate(names):
            low,high=bh[j]-1.96*se[j],bh[j]+1.96*se[j]; ci_type='Wald'; pval=2*norm.sf(abs(bh[j]/se[j])) if se[j]>0 else np.nan
            if method=='L2':
                free=np.arange(len(bh))!=j
                def profile(v):
                    def unpack(z):
                        b=bh.copy();b[free]=z;b[j]=v;return b
                    r=minimize(lambda z:fun(unpack(z)),bh[free],jac=lambda z:jac(unpack(z))[free],hess=lambda z:hess(unpack(z))[np.ix_(free,free)],method='trust-exact',options={'gtol':1e-8,'maxiter':300})
                    assert np.max(abs(jac(unpack(r.x))[free]))<1e-5
                    return 2*(r.fun-fit.fun)-3.841458820694124
                bounds=[]
                for sign in [-1,1]:
                    step=max(se[j]*2,.2)
                    while profile(bh[j]+sign*step)<0:step*=2
                    bounds.append(root_scalar(profile,bracket=sorted([bh[j],bh[j]+sign*step]),xtol=1e-7).root)
                low,high=bounds;ci_type='penalized_profile_likelihood';pval=np.nan
            # Continuous coefficients are converted back to one original predictor unit.
            beta=bh[j]/scales[j]; low/=scales[j]; high/=scales[j]
            valid=stable
            rows.append(dict(**diag,term=name,beta=beta if valid else np.nan,OR=np.exp(beta) if valid else np.nan,lo=np.exp(low) if valid else np.nan,hi=np.exp(high) if valid else np.nan,p=pval if valid else np.nan,ci_type=ci_type,lambda_penalty=lam,diagnostic_optimizer_beta=float(beta),unit='original predictor unit; intercept centered' if j<=len(features) else 'vs reference',status='finite' if valid else 'no_reliable_finite_MLE'))
          print('regression',endpoint,cls,model,method,'separation',separated,flush=True)
    pd.DataFrame(rows).to_csv(O/'adjusted_regressions.csv',index=False);dump(O/'regression_diagnostics.json',diagnostics)

def report():
    spec=json.loads((CONFIG).read_text(encoding='utf-8')); check=json.loads((O/'reproduction.json').read_text()); f=pd.read_csv(O/'drug_class_assignments.csv'); s=pd.read_csv(O/'stratified_metrics.csv'); r=pd.read_csv(O/'adjusted_regressions.csv'); perm=pd.read_csv(O/'within_class_permutations.csv'); prior=pd.read_csv(O/'class_prior_metrics.csv'); diag=json.loads((O/'regression_diagnostics.json').read_text())
    def records(df):return json.loads(df.to_json(orient='records'))
    summary=dict(reproduction=check,coverage=records(f.groupby('cohort').agg(n=(ID,'size'),LiverTox_mapped=('LiverTox_fine',lambda x:sum(x!='Unmapped')),SOC_mapped=('FAERS_SOC_fine',lambda x:sum(x!='Unmapped'))).reset_index()),retained=spec['retained'],regression_diagnostics=diag,permutations=records(perm),class_priors=records(prior),F0_regression=records(r[r.term=='F0_logit']),limitations=['Six rather than five LiverTox groups to retain development rank4 Antineoplastic; explicit specification conflict resolution.','Target association models are not F0 training or validation of refitted predictions.','No utilization/exposure denominator; hepatic reports are not utilization.','Empirical observed SOC is not licensed primary SOC; indications share FAERS reporting process.','Retrospective LiverTox 2026 snapshot; no LiverTox DILI likelihood or label used.','Exploratory uncorrected multiple comparisons; state-stratified bootstrap conditions on class/state composition.','Unmapped probability rows are fixed in full permutation tests; mapped-only tests isolate exchangeable subset.'])
    dump(O/'summary.json',summary)
def main():
    if '--prepare' in sys.argv:prepare();return
    if '--report' in sys.argv:report();return
    assert json.loads((O/'reproduction.json').read_text())['passed']
    spec=json.loads((CONFIG).read_text(encoding='utf-8'))

    f=pd.read_csv(O/'drug_class_assignments.csv'); t=pd.read_parquet(D/'target_evaluated_predictions.parquet').merge(f[f.cohort=='target'].drop(columns='state'),on=ID,validate='one_to_one').sort_values(ID).reset_index(drop=True)
    # Frozen log_observed_dili is log1p(hepatic case count); verify directly against feature matrix.
    ft=pd.read_parquet(D/'target_feature_matrix.parquet').set_index(ID).loc[t[ID]]
    assert np.allclose(ft.log_observed_dili,t.log_observed_dili)
    if '--five' in sys.argv:
        old_s=pd.read_csv(O/'stratified_metrics.csv'); old_r=pd.read_csv(O/'adjusted_regressions.csv'); old_d=json.loads((O/'regression_diagnostics.json').read_text())
        stratified(t,['LiverTox_class5']); regressions(t,['LiverTox_class5'])
        pd.concat([old_s[old_s.system!='LiverTox_class5'],pd.read_csv(O/'stratified_metrics.csv')]).to_csv(O/'stratified_metrics.csv',index=False)
        pd.concat([old_r[old_r.system!='LiverTox_class5'],pd.read_csv(O/'adjusted_regressions.csv')]).to_csv(O/'adjusted_regressions.csv',index=False)
        dump(O/'regression_diagnostics.json',[d for d in old_d if d['system']!='LiverTox_class5']+json.loads((O/'regression_diagnostics.json').read_text()));report();return
    if '--regression' in sys.argv:regressions(t);return
    stratified(t); permutations(t,f); regressions(t); report()

if __name__=='__main__': main()
