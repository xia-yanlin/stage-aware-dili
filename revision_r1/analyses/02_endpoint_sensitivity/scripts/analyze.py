from common import *
from scipy.stats import norm,rankdata

K=(10,20,40)
MODELS=('p2','case_count','IC025')
PV=('log_observed_dili','ic025')

def samples(y,n):
    rng=np.random.default_rng(SPEC['bootstrap']['seed'])
    groups=[np.flatnonzero(y==c) for c in np.unique(y)]
    return np.sort(np.concatenate([rng.choice(g,(n,len(g))) for g in groups],axis=1),axis=1)

def entry(value,draws,**fields):
    low,high=np.percentile(draws,[2.5,97.5])
    return dict(**fields,estimate=float(value),ci_low=float(low),ci_high=float(high))

def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)

def ranks(s,idx,kind):
    v=s[idx]
    if kind=='stable':
        order=np.argsort(-v,axis=1,kind='stable')
    else:
        # pandas nargsort: reverse input before ascending quicksort, then reverse result.
        order=v.shape[1]-1-np.argsort(v[:,::-1],axis=1,kind='quicksort')[:,::-1]
    return np.take_along_axis(idx,order,axis=1)

def aucs(y,s,idx):
    pos=y[idx]==3
    n=pos.sum(axis=1)
    return ((rankdata(s[idx],axis=1)*pos).sum(1)-n*(n+1)/2)/(n*(len(y)-n))

def placements(y,s):
    a=s[y==3,None]
    b=s[y==2]
    w=(a>b)+0.5*(a==b)
    return w.mean(1),w.mean(0)

def analyze_auc(y,scores,cohort):
    active=y>=2
    y=y[active]
    idx=samples(y,2000)
    auc={}
    place={}
    rows=[]
    for name,score in scores.items():
        s=score[active]
        place[name]=placements(y,s)
        auc[name]=(place[name][0].mean(),aucs(y,s,idx))
        rows.append(entry(*auc[name],cohort=cohort,score=name,comparator='',p_delong=np.nan))
    for name in ['p2','conditional']:
        for c in MODELS[1:]:
            a,b=auc[name]
            u,v=auc[c]
            var=sum(np.var(h-j,ddof=1)/len(h) for h,j in zip(place[name],place[c]))
            p=2*norm.sf(abs(a-u)/np.sqrt(var)) if var else float(a==u)
            rows.append(entry(a-u,b-v,cohort=cohort,score=name,comparator=c,p_delong=p))
    return rows

def review(y,ordered,endpoint):
    pos=y[ordered]>=2 if endpoint=='established' else y[ordered]==3
    hits=pos.cumsum(axis=1)
    den=hits[:,-1]
    values={('K0.5',0):np.argmax(2*hits>=den[:,None],axis=1)+1}
    for k in K:
        h=hits[:,k-1]
        for metric,val in [('hits',h),('precision',h/k),('recall',h/den)]:
            values[(metric,k)]=val
    return values

def review_analysis(y,scores,four=False):
    rows=[];comp=[];raw={}
    idx=np.vstack([np.arange(len(y)),samples(y,5000)])
    for name,s in scores.items():
        ordered=ranks(s,idx,'quicksort' if name in MODELS[1:] else 'stable')
        if not four:
            for k in K:
                counts=(y[ordered[:,:k],None]==np.arange(4)).sum(axis=1)
                for j,label in enumerate(NAMES):
                    comp.append(entry(counts[0,j],counts[1:,j],score=name,k=k,label=label))
        for ep in (['most','established'] if four else ['most']):
            for (metric,k),v in review(y,ordered,ep).items():
                rows.append(entry(v[0],v[1:],score=name,endpoint=ep,metric=metric,k=k,comparator=''))
                raw[name,metric,k]=v
    if not four:
        for c in MODELS[1:]:
            for (name,m,k),v in raw.items():
                if name=='p2':
                    delta=v-raw[c,m,k]
                    rows.append(entry(delta[0],delta[1:],score=name,endpoint='most',metric=m,k=k,comparator=c))
    return rows,comp

def losses(y,p):
    values={'Brier':((p-np.eye(3)[y])**2).sum(1),'log_loss':-np.log(p[np.arange(len(y)),y])}
    for order in ([1,0,2],[0,2,1]):
        z=np.argsort(order)[y]
        values['RPS_'+''.join(map(str,order))]=((p[:,order].cumsum(1)[:,:2]-(z[:,None]<=np.arange(2)))**2).mean(1)
    return values

def main():
    gate()
    labels=pd.read_csv(OUT/'label_audit.csv').set_index(ID)
    auc=[]
    for cohort in ('source','target'):
        if cohort=='source':
            d=load('source_feature_matrix')
            o=load('source_repeated_oof_predictions').query('model=="catboost_full_d5"').loc[d.index]
            assert np.array_equal(d.state,o.state)
            p=probs(o)
        else:
            d=load('target_evaluated_predictions')
            p=probs(d,'raw_')
        y=labels.loc[d.index,'v2'].map(NAMES.index).to_numpy()
        assert np.array_equal(np.minimum(2,y),d.state)
        scores=dict(p2=p[:,2],conditional=p[:,2]/p[:,1:].sum(1),case_count=d[PV[0]].to_numpy(),IC025=d.ic025.to_numpy())
        auc.extend(analyze_auc(y,scores,cohort))
    save('less_vs_most_auroc',auc)
    rows,comp=review_analysis(y,{m:scores[m] for m in MODELS})
    save('most_recall',rows);save('topk_composition',comp)
    z=d.state.to_numpy()
    tables={'p2':losses(z,p)}
    uni=load('pv_univariate_target_predictions')
    for m,f in zip(MODELS[1:],PV):
        sub=uni[uni.feature==f].loc[d.index]
        assert np.array_equal(sub.state,z)
        tables[m]=losses(z,probs(sub))
    idx=samples(y,2000)
    rows=[]
    for name,measures in tables.items():
        for metric,v in measures.items():
            rows.append(entry(v.mean(),v[idx].mean(1),score=name,metric=metric,comparator=''))
            if name!='p2':
                delta=tables['p2'][metric]-v
                rows.append(entry(delta.mean(),delta[idx].mean(1),score='p2',metric=metric,comparator=name))
    save('order_free_metrics',rows)

def four_analysis():
    labels=pd.read_csv(OUT/'label_audit.csv').set_index(ID)
    rows=[]
    for cohort in ('source','target'):
        p=pd.read_csv(OUT/(cohort+'_four_class_predictions.csv')).set_index(ID)
        y=labels.loc[p.index,'v2'].map(NAMES.index).to_numpy()
        idx=samples(y,2000)
        loss=((p.to_numpy().cumsum(1)[:,:3]-(y[:,None]<=np.arange(3)))**2).mean(1)
        rows.append(entry(loss.mean(),loss[idx].mean(1),cohort=cohort,metric='RPS4',score='four_class'))
    scores={'P(most)':p.most.to_numpy(),'P(less)+P(most)':(p.less+p.most).to_numpy()}
    locked=load('target_evaluated_predictions').loc[p.index,'raw_probability_state_2'].to_numpy()
    both=np.vstack([np.arange(len(y)),idx])
    lrank=rankdata(locked[both],axis=1)
    for name,s in scores.items():
        rr=rankdata(s[both],axis=1)
        a=rr-rr.mean(1,keepdims=True)
        b=lrank-lrank.mean(1,keepdims=True)
        rho=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        rows.append(entry(rho[0],rho[1:],cohort='target',metric='Spearman',score=name))
    reviewrows,_=review_analysis(y,scores,True)
    rows.extend(dict(cohort='target',**r) for r in reviewrows)
    save('four_class_metrics',rows)

if __name__=='__main__':
    import sys
    if '--four' in sys.argv: four_analysis()
    else: main()
