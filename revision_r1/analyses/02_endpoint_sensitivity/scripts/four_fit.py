from common import *
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

def main():
    gate()
    labels=pd.read_csv(OUT/'label_audit.csv').set_index(ID)
    src=load('source_feature_matrix')
    cols=SPEC['features']
    tgt=pd.read_parquet(BASE/'target_feature_matrix.parquet',columns=[ID,*cols]).set_index(ID)
    x=src[cols].to_numpy(float)
    y=labels.loc[src.index,'v2'].map(NAMES.index).to_numpy()
    params={k:SPEC['model'][k] for k in ('loss_function','depth','learning_rate','l2_leaf_reg','iterations')}
    def fit(a,b,seed):
        m=CatBoostClassifier(**params,random_seed=seed,thread_count=6,allow_writing_files=False,verbose=False)
        return m.fit(x[a],y[a]).predict_proba(b)
    oof=np.zeros((len(x),4))
    target=np.zeros((len(tgt),4))
    for r in range(5):
        for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20260826+r).split(x,src.state)):
            oof[b]+=fit(a,x[b],20271826+10*r+f)/5
        target+=fit(slice(None),tgt[cols].to_numpy(float),20310826+r)/5
        print('Completed repeat',r+1,flush=True)
    for name,idx,p in [('source',src.index,oof),('target',tgt.index,target)]:
        assert np.allclose(p.sum(1),1)
        pd.DataFrame(p,index=idx,columns=NAMES).to_csv(OUT/(name+'_four_class_predictions.csv'))

if __name__=='__main__':
    main()
