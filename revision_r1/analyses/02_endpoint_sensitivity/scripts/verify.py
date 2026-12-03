from common import *
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, log_loss

def main():
    gate()
    labels=pd.read_csv(OUT/'label_audit.csv').set_index(ID)
    def read(name):
        return pd.read_csv(OUT/(name+'.csv'))
    def get(table,**keys):
        rows=table
        for key,value in keys.items():
            rows=rows[rows[key]==value]
        assert len(rows)==1,keys
        return rows.estimate.iloc[0]
    auc=read('less_vs_most_auroc').query('comparator.isna()',engine='python')
    four=read('four_class_metrics')
    for cohort in ('source','target'):
        pred=read(cohort+'_four_class_predictions').set_index(ID)
        d=load(cohort+'_feature_matrix').loc[pred.index]
        y=labels.loc[pred.index,'v2'].map(NAMES.index).to_numpy()
        assert len(pred)==(812 if cohort=='source' else 264) and pred.index.is_unique
        p=pred[NAMES].to_numpy()
        assert (p>=0).all() and np.allclose(p.sum(1),1)
        rps=sum(np.mean(((y<=k)-p[:,:k+1].sum(1))**2) for k in range(3))/3
        assert np.isclose(get(four,cohort=cohort,metric='RPS4'),rps)
        if cohort=='source':
            pp=probs(load('source_repeated_oof_predictions').query('model=="catboost_full_d5"').loc[d.index])
        else:
            pp=probs(load('target_evaluated_predictions').loc[d.index],'raw_')
        scores={'p2':pp[:,2],'conditional':pp[:,2]/pp[:,1:].sum(1),'case_count':d.log_observed_dili,'IC025':d.ic025}
        for name,score in scores.items():
            val=roc_auc_score(y[y>=2]==3,np.asarray(score)[y>=2])
            assert np.isclose(get(auc,cohort=cohort,score=name),val)
    composition=read('topk_composition')
    for name in ('p2','case_count','IC025'):
        order=pd.Series(scores[name]).reset_index(drop=True).sort_values(ascending=False,kind='stable' if name=='p2' else 'quicksort').index
        for k in [10,20,40]:
            for i,label in enumerate(NAMES):
                assert get(composition,score=name,k=k,label=label)==(y[order[:k]]==i).sum()
    for name,score in [('P(most)',p[:,3]),('P(less)+P(most)',p[:,2:].sum(1))]:
        assert np.isclose(spearmanr(pp[:,2],score).statistic,get(four,score=name,metric='Spearman'))
        for ep,pos in [('most',y==3),('established',y>=2)]:
            cumulative=pos[np.argsort(-score,kind='stable')].cumsum()
            assert get(four,score=name,endpoint=ep,metric='K0.5')==np.flatnonzero(2*cumulative>=sum(pos))[0]+1
            for k in [10,20,40]:
                assert get(four,score=name,endpoint=ep,metric='hits',k=k)==cumulative[k-1]
    losses=read('order_free_metrics')
    assert np.isclose(log_loss(d.state,pp),get(losses[losses.comparator.isna()],score='p2',metric='log_loss'))
    audit=dict(verified=True,source_n=812,target_n=264,feature_count=len(SPEC['features']),model=SPEC['model'],bootstrap=SPEC['bootstrap'],confidence_level=0.95,manuscript='JTRM-D-26-19640',reviewers=['R2-1','R2-2','R2-23','R3-2'],labels='2.0',source_version_audit='1.0 vs 2.0')
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':
    main()
