from analysis import *
from strata_data import mapping, exposure
from scipy.special import logit
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
import statsmodels.api as sm


def rng():
    return np.random.default_rng(SPEC["seed"])


def draws(y, B, counts=None, generator=None):
    generator = rng() if generator is None else generator
    blocks = []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        size = len(members) if counts is None else counts[c]
        blocks.append(generator.choice(members, (B, size)))
    return np.sort(np.column_stack(blocks), axis=1)


def interval(values):
    return dict(zip(["lo","hi"], np.quantile(values, [.025,.975])))


def rank_analysis(y, scores):
    idx = np.arange(len(y))
    h, k = review(y,scores,idx)
    prev = np.mean(y==2)
    den = np.array(KS)[:,None]*prev
    boot = np.array([review(y,scores,i)[0] for i in draws(y,5000)])/den
    rows = []
    for a,K in enumerate(KS):
        for j,m in enumerate(METHODS):
            vals = boot[:,a,j]
            rows.append(dict(method=m,K=K,hits=h[a,j],precision=h[a,j]/K,recall=h[a,j]/sum(y==2),
                prevalence=prev,ef=h[a,j]/den[a,0],**interval(vals),
                locked_minus_method=(h[a,0]-h[a,j])/den[a,0],diff_lo=np.quantile(boot[:,a,0]-vals,.025),
                diff_hi=np.quantile(boot[:,a,0]-vals,.975),B=len(vals)))
    save("enrichment",rows)
    rows, raw = [], []
    gen = rng()
    for frac in SPEC["prevalence"]["fractions"]:
        n2 = round(len(y)*frac)
        n0 = round((len(y)-n2)*sum(y==0)/sum(y!=2))
        counts = [n0,len(y)-n2-n0,n2]
        vals = np.array([review(y,scores,i)[1] for i in draws(y,2000,counts,gen)])
        values = np.column_stack([vals,vals[:,0]-vals[:,1]])
        names = METHODS+["locked_minus_case_count"]
        raw.append(pd.DataFrame(values,columns=names).assign(requested=frac,draw=np.arange(1,2001)))
        for name,v in zip(names,values.T):
            rows.append(dict(requested=frac,actual=n2/len(y),n0=n0,n1=counts[1],n2=n2,half=int(np.ceil(n2/2)),method=name,
                             median=np.median(v),q025=np.quantile(v,.025),q975=np.quantile(v,.975),B=len(v)))
    save("prevalence_resampling",rows)
    pd.concat(raw).to_csv(OUT/"prevalence_draws.csv",index=False)


def weight_draws(y):
    idx = draws(y,2000)
    return np.array([np.bincount(i,minlength=len(y)) for i in idx])


def stratum(y, probs, group, methods, metrics):
    n = len(y)
    base = dict(group=group,n=n,**{f"n{c}":int(sum(y==c)) for c in range(3)})
    if not n:
        return []
    w = weight_draws(y)
    rows = []
    for metric in metrics:
        reference = None
        for m in methods:
            p = probs[m]
            value,ci_ok,pval = np.nan,False,np.nan
            sims = None
            placements = None
            if metric == "rps":
                loss = losses(y,p)
                value,sims,ci_ok = loss.mean(), w@loss/n,n>=10
            else:
                pos = y==2 if metric=="conditional_auc" else y>=1
                neg = y==1 if metric=="conditional_auc" else y==0
                s = p[:,2]/p[:,1:].sum(1) if metric=="conditional_auc" else p[:,1:].sum(1)
                if pos.any() and neg.any():
                    diff = s[pos,None]-s[None,neg]
                    kernel = (diff>0)+.5*(diff==0)
                    value = kernel.mean()
                    sims = ((w[:,pos]@kernel)*w[:,neg]).sum(axis=1)/(pos.sum()*neg.sum())
                    placements = (kernel.mean(axis=1),kernel.mean(axis=0))
                    ci_ok = min(pos.sum(),neg.sum())>=5
            if reference is None:
                reference = (value,sims,placements)
            delta = reference[0]-value
            if m!="locked" and placements is not None and min(map(len,placements))>=2:
                var = sum(np.var(a-b,ddof=1)/len(a) for a,b in zip(reference[2],placements))
                if var>0:
                    pval=2*norm.sf(abs(delta)/np.sqrt(var))
                elif delta==0:
                    pval=1.
            rows.append(dict(**base,method=m,metric=metric,estimate=value,
                **(interval(sims) if ci_ok else dict(lo=np.nan,hi=np.nan)),
                locked_minus_method=delta,diff_lo=np.quantile(reference[1]-sims,.025) if ci_ok else np.nan,
                diff_hi=np.quantile(reference[1]-sims,.975) if ci_ok else np.nan,delong_p=pval))
    return rows


def adjustment(source,target,y,p):
    rows=[]
    sy=source.state.to_numpy()
    estimates={"target":[],"source_oof":[]}
    for name,cols in [("base",SPEC["base"]),("base_plus_age",SPEC["base"]+["log_age"])]:
        def model():
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),LogisticRegression(C=.3,max_iter=5000,random_state=20260826))
        x=source[cols].to_numpy()
        oof=np.zeros((len(x),3))
        for repeat in range(5):
            for train,test in StratifiedKFold(5,shuffle=True,random_state=20260826+repeat).split(x,sy):
                oof[test]+=model().fit(x[train],sy[train]).predict_proba(x[test])/5
        estimates["source_oof"].append(losses(sy,oof))
        estimates["target"].append(losses(y,model().fit(x,sy).predict_proba(target[cols].to_numpy())))
    for cohort, ls in estimates.items():
        labels=sy if cohort=="source_oof" else y
        i=draws(labels,2000)
        for name,loss in zip(["base","base_plus_age","augmented_minus_base"],[*ls,ls[1]-ls[0]]):
            rows.append(dict(cohort=cohort,n=len(labels),term=name,metric="rps",estimate=loss.mean(),**interval(loss[i].mean(1))))
    era=target.era.to_numpy()
    keep=(y>=1)&(era!="missing")
    # A pure-outcome era has no finite intercept under the unpenalized model.
    # Other coefficients have the limiting fit from the overlapping eras.
    eligible=[g for g in ["≤2010","2011–2015","≥2016"] if len(set(y[keep&(era==g)]))==2]
    fit_mask=keep&np.isin(era,eligible)
    X=pd.DataFrame({"logit_p2":logit(p[fit_mask,2])})
    for group in eligible[1:]:
        X[group]=(era[fit_mask]==group).astype(float)
    fit=sm.Logit((y[fit_mask]==2).astype(int),sm.add_constant(X)).fit(disp=False)
    for term in ["logit_p2","2011–2015","≥2016"]:
        valid=term in fit.params
        ci=np.exp(fit.conf_int().loc[term]) if valid else [np.nan]*2
        rows.append(dict(cohort="target_dated_Y>=1",n=int(keep.sum()),n_overlap=int(fit_mask.sum()),reference=eligible[0],term=term,metric="odds_ratio",
            estimate=np.exp(fit.params[term]) if valid else np.nan,lo=list(ci)[0],hi=list(ci)[1],p=fit.pvalues[term] if valid else np.nan))
    save("approval_era_adjustment",rows)


def permutations(y,p,atc):
    rows=[]
    for scope,mask in [("all_missing_fixed",np.ones(len(y),bool)),("known_only",atc!="")]:
        a,s,l=atc[mask],p[mask,2],y[mask]
        if len(l)<=40:
            rows.append(dict(scope=scope,n=len(l),status="insufficient_for_nontrivial_top40"))
            continue
        order=np.argsort(-s,kind="stable")[:40]
        groups=[np.flatnonzero(a==g) for g in set(sorted(a)) if g]
        groups.sort(key=lambda g:g[0])
        gen=rng()
        hits=[]
        for _ in range(5000):
            perm=s.copy()
            for g in groups:
                perm[g]=gen.permutation(s[g])
            hits.append(sum(l[np.argsort(-perm,kind="stable")[:40]]==2))
        h=np.array(hits)
        obs=sum(l[order]==2)
        for number,count in zip(*np.unique(h,return_counts=True)):
            rows.append(dict(scope=scope,n=len(l),mapped=int(sum(a!="")),known_in_top40=int(sum(a[order]!="")),
                exchangeable_top40_positions=sum(len(np.intersect1d(order,g)) for g in groups if len(np.intersect1d(order,g))<len(g)),
                observed=obs,permuted_hits=number,frequency=count,B=len(h),median=np.median(h),q025=np.quantile(h,.025),
                q975=np.quantile(h,.975),p=(1+sum(h>=obs))/(1+len(h)),status="computed"))
    save("atc_permutation",rows)


def main():
    t,y,p,scores=inputs()
    rank_analysis(y,scores)
    drugs=mapping()
    source=drugs.query("cohort=='source'")
    target=drugs.query("cohort=='target'").set_index(ID).loc[t[ID]].reset_index()
    assert np.array_equal(y,target.state)
    exposure(target)
    probs={"locked":p}
    pv=pd.read_parquet(DATA/"pv_univariate_target_predictions.parquet")
    for m,feature in zip(METHODS[1:],SPEC["ranks"][1:]):
        a=pv[pv.feature==feature].set_index(ID).loc[t[ID]]
        assert np.array_equal(a.state,y)
        probs[m]=a[[f"probability_state_{c}" for c in range(3)]].to_numpy()
    rows=[]
    for g in ["≤2010","2011–2015","≥2016","missing"]:
        mask=target.era.to_numpy()==g
        rows+=stratum(y[mask],{m:v[mask] for m,v in probs.items()},g,METHODS,["conditional_auc","any_auc","rps"])
    save("approval_era_strata",rows)
    adjustment(source,target,y,p)
    rows=[]
    for g in sorted(set(target.atc)-{""}):
        mask=target.atc.to_numpy()==g
        if sum(y[mask]==2)>=5:
            rows+=stratum(y[mask],{m:v[mask] for m,v in probs.items()},g,METHODS[:2],["conditional_auc"])
        else:
            rows.append(dict(group=g,n=sum(mask),**{f"n{c}":sum(y[mask]==c) for c in range(3)},metric="below_state2_threshold"))
    save("atc_strata",rows)
    permutations(y,p,target.atc.to_numpy())


if __name__=="__main__":
    main()
