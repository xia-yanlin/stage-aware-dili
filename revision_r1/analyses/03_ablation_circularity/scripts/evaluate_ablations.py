from common import *
import sys,time

def evaluate(cohort, methods, comparators=('F0','case_count')):
    first=next(iter(methods.values()));y=first['y'];n=len(y)
    for m in methods.values():assert np.array_equal(m['y'],y)
    points={};draws={};rows=[];pairs=[]
    for name,m in methods.items():
        p=m['p'];raw=m.get('raw');rank=p[:,2] if raw is None else raw
        points[name]={**performance(y,p,raw),**rank_metrics(y,rank,raw is not None)}
        draws[name]={k:[] for k in points[name]}
    for b,ix in enumerate(strata_draws(y,5000)):
        for name,m in methods.items():
            p=m['p'][ix];raw=None if m.get('raw') is None else m['raw'][ix]
            vals=rank_metrics(y[ix],p[:,2] if raw is None else raw,raw is not None)
            if b<2000: vals.update(performance(y[ix],p,raw))
            for k,v in vals.items():draws[name][k].append(v)
        if (b+1)%1000==0: print(cohort,'bootstrap',b+1,flush=True)
    for name,point in points.items():
        for metric,value in point.items():
            ci=np.quantile(draws[name][metric],[.025,.975]);rows.append({'cohort':cohort,'method':name,'n':n,'n0':int((y==0).sum()),'n1':int((y==1).sum()),'n2':int((y==2).sum()),'feature_count':SPEC['feature_sets'].get(name,{}).get('n_features',1),'metric':metric,'estimate':value,'ci_low':ci[0],'ci_high':ci[1],'bootstrap_n':len(draws[name][metric])})
        if name in ('case_count','IC025'):continue
        for reference in comparators:
            if name==reference:continue
            for metric,value in point.items():
                if metric not in points[reference]:continue
                diff=np.asarray(draws[name][metric])-np.asarray(draws[reference][metric]);ci=np.quantile(diff,[.025,.975]);pv=np.nan
                if metric in ('any_auc','conditional_auc'):
                    scores=[]
                    for nm in (name,reference):
                        m=methods[nm];p=m['p'];anyp=p[:,1:].sum(axis=1)
                        scores.append(m['raw'] if m.get('raw') is not None else (anyp if metric=='any_auc' else p[:,2]/anyp))
                    mask=np.ones(n,bool) if metric=='any_auc' else y>=1
                    yy=(y[mask]>=1).astype(int) if metric=='any_auc' else (y[mask]==2).astype(int)
                    pv=delong(yy,scores[0][mask],scores[1][mask])
                pairs.append({'cohort':cohort,'method':name,'reference':reference,'contrast':name+' minus '+reference,'metric':metric,'estimate':value-points[reference][metric],'ci_low':ci[0],'ci_high':ci[1],'bootstrap_n':len(diff),'delong_p':pv})
    return pd.DataFrame(rows),pd.DataFrame(pairs)

def main():
    if '--wait-for-fits' in sys.argv:
        while not (OUT/'F1_reproduction_check.json').exists():time.sleep(5)
    assert json.loads((OUT/'baseline_verification.json').read_text())['all_pass']
    allmetrics=[];allpairs=[]
    for cohort in ['source_oof','target']:
        methods={}
        for name in ['F0','F1','F2','F3','F4','F5','case_count']:
            df=pd.read_parquet(OUT/f'{cohort}_{name}_predictions.parquet').sort_values(ID)
            methods[name]={'y':df.state.to_numpy(int),'p':df[PC].to_numpy(),'raw':df.raw_score.to_numpy() if name=='case_count' else None}
        metrics,pairs=evaluate(cohort,methods);allmetrics.append(metrics);allpairs.append(pairs)
    pd.concat(allmetrics).to_csv(OUT/'ablation_metrics.csv',index=False)
    pd.concat(allpairs).to_csv(OUT/'ablation_paired_differences.csv',index=False)

if __name__=='__main__':main()
