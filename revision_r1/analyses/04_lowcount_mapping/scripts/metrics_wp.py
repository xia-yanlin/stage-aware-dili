import sys
from scipy.stats import norm
from common_wp import *

def weights(y,B):
    rng=np.random.default_rng(20261126)
    out=np.zeros((B+1,len(y)),int)
    out[0]=1
    for state in np.unique(y):
        g=np.flatnonzero(y==state)
        draws=rng.choice(g,size=(B,len(g)),replace=True)
        np.add.at(out,(np.arange(1,B+1)[:,None],draws),1)
    return out

def binary(y,score,w):
    pos=score[y]
    neg=score[~y]
    if not len(pos) or not len(neg):
        return (np.full(len(w),np.nan),)*2,(np.array([]),np.array([]))
    ordered=np.argsort(-score,kind='stable')
    ends=np.r_[np.where(np.diff(score[ordered]))[0],len(score)-1]
    tp=(w[:,ordered]*y[ordered]).cumsum(axis=1)[:,ends]
    fp=(w[:,ordered]*(~y[ordered])).cumsum(axis=1)[:,ends]
    dtp=np.diff(tp,axis=1,prepend=0)
    dfp=np.diff(fp,axis=1,prepend=0)
    auc=(dfp*(tp-0.5*dtp)).sum(axis=1)/(len(pos)*len(neg))
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=tp+fp>0)
    ap=(dtp*precision).sum(axis=1)/len(pos)
    kernel=(pos[:,None]>neg)+0.5*(pos[:,None]==neg)
    return (auc,ap),(kernel.mean(axis=1),kernel.mean(axis=0))

def evaluate(frame,group,ranking):
    f=frame.sort_values(ID)
    y=f.state.to_numpy()
    w=weights(y,2000)
    wr=weights(y,5000) if ranking else None
    methods=['full','count','ic025']+(['hepatic'] if ranking else [])
    data,placements={},{}
    for name in methods:
        result={}
        if name!='hepatic':
            p=f[[f'{name}_p{i}' for i in range(3)]].to_numpy()
            loss=np.square(p.cumsum(axis=1)[:,:2]-(y[:,None]<=np.arange(2))).mean(axis=1)
            result['rps']=w@loss/len(y)
            for conditional in [False,True]:
                k='conditional' if conditional else 'any'
                use=y>=1 if conditional else np.ones(len(y),bool)
                s=p[:,1:].sum(axis=1)
                score=p[:,2]/s if conditional else s
                (auc,ap),v=binary(y[use]==2 if conditional else y[use]>=1,score[use],w[:,use])
                result[k+'_auc']=auc
                placements[name,k+'_auc']=v
                if ranking:
                    result[k+'_ap']=ap
        if ranking:
            col={'full':'full_p2','count':'log_observed_dili','ic025':'ic025','hepatic':'cumulative_dili_ps_cases'}[name]
            ordered=np.argsort(-f[col].to_numpy(),kind='stable')
            positive=(y[ordered]==2)
            reviewed=wr[:,ordered].cumsum(axis=1)
            found=(wr[:,ordered]*positive).cumsum(axis=1)
            for pc in [10,20]:
                k=int(np.ceil(len(y)*pc/100))
                j=np.argmax(reviewed>=k,axis=1)
                rows=np.arange(len(wr))
                hits=found[rows,j]-(reviewed[rows,j]-k)*positive[j]
                result[f'hits_{pc}pct']=hits
                result[f'precision_{pc}pct']=hits/k
                result[f'recall_{pc}pct']=hits/positive.sum() if positive.any() else np.full(len(wr),np.nan)
            half=(positive.sum()+1)//2
            j=np.argmax(found>=half,axis=1)
            result['k50']=reviewed[np.arange(len(wr)),j]-(found[np.arange(len(wr)),j]-half) if half else np.full(len(wr),np.nan)
        data[name]=result
    rows=[]
    def record(name,k,v,pval=None):
        ci=np.quantile(v[1:],[.025,.975])
        rows.append(dict(group=group,n=len(f),state0=sum(y==0),state1=sum(y==1),state2=sum(y==2),
                         min_cases=f.cumulative_total_ps_cases.min(),max_cases=f.cumulative_total_ps_cases.max(),
                         method=name,metric=k,estimate=v[0],ci_low=ci[0],ci_high=ci[1],delong_p=pval))
    for name,result in data.items():
        for k,v in result.items():
            record(name,k,v)
            if name=='full':
                continue
            pval=None
            if k.endswith('_auc'):
                a,b=placements['full',k]
                c,d=placements[name,k]
                if min(len(a),len(b))>1:
                    var=np.var(a-c,ddof=1)/len(a)+np.var(b-d,ddof=1)/len(b)
                    delta=data['full'][k][0]-v[0]
                    pval=2*norm.sf(abs(delta)/np.sqrt(var)) if var>0 else (1 if delta==0 else np.nan)
            record('full_minus_'+name,k,data['full'][k]-v,pval)
    return pd.DataFrame(rows)

def volume():
    ref,p,_=target()
    f=ref.reset_index().copy()
    for name,values in p.items():
        for j in range(3):
            f[f'{name}_p{j}']=values[:,j]
    strict=pd.read_parquet(FROZEN/'target_strict_snapshot_analysis.parquet',columns=[ID,'cumulative_total_ps_cases'])
    f=f.merge(strict,on=ID,validate='one_to_one')
    f['volume'],bins=pd.qcut(f.cumulative_total_ps_cases,3,labels=['low','mid','high'],retbins=True)
    (OUT/'volume_cutpoints.json').write_text(json.dumps(bins.tolist()))
    pd.concat([evaluate(s,str(group),False) for group,s in f.groupby('volume',observed=True)]).to_csv(OUT/'volume_strata_metrics.csv',index=False)

if __name__=='__main__':
    gate()
    if sys.argv[1]=='volume':
        volume()
    else:
        f=pd.read_parquet(OUT/'lowcount_predictions.parquet')
        pd.concat([evaluate(g,n,True) for n,g in [('pooled',f),*f.groupby('cohort')]]).to_csv(OUT/'lowcount_metrics.csv',index=False)
