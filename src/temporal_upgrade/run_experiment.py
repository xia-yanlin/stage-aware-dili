from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
import catboost
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/'data/modeling_outputs'
OUT=ROOT/'data/temporal_upgrade_outputs'
SEED=20260826
ID='analysis_active_moiety_id'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metric(y,p,ids):
    order=np.lexsort((np.asarray(ids,str),-p))
    return {'auroc':float(roc_auc_score(y,p)), 'auprc':float(average_precision_score(y,p)),
            'brier':float(brier_score_loss(y,p)), 'log_loss':float(log_loss(y,p)),
            **{f'hits_at_{k}':int(y[order[:k]].sum()) for k in [10,20,40]}}

def main():
    if OUT.exists(): raise RuntimeError('Results already exist; refusing overwrite')
    OUT.mkdir()
    files=[INPUT/n for n in ['source_feature_matrix.parquet','feature_matrix_manifest.json','temporal_revision_features.parquet','temporal_revision_oof_predictions.parquet']]
    manifest=json.loads(files[1].read_text(encoding='utf-8'))
    features=sorted(set(sum(manifest['blocks'].values(),[])))
    assert len(features)==196
    assert not set(features)&{'state','label_v1','label_v2','upward_revision',ID,'compound_names'}
    historical=pd.read_parquet(files[2]).query("cutoff == '2015Q4'").reset_index(drop=True)
    source=pd.read_parquet(files[0],columns=[ID,*features]).set_index(ID)
    xsource=source.loc[historical[ID],features].to_numpy(float)
    y=historical.upward_revision.to_numpy(int)
    ids=historical[ID].to_numpy()
    assert len(y)==430 and y.sum()==46 and len(set(ids))==430
    assert np.isfinite(xsource).all()
    xfull=np.column_stack([historical.old_ambiguous.to_numpy(float),xsource])
    xbase=historical[['old_ambiguous','log_dili','log_total']].to_numpy(float)
    pre={'started_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(ROOT/'PROTOCOL.md'),
         'script_sha256':sha(Path(__file__)),'input_sha256':{str(p):sha(p) for p in files},
         'python':sys.version,'platform':platform.platform(),'versions':{'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'catboost':catboost.__version__},
         'n':430,'events':46,'primary':'full_content_catboost','full_feature_columns':['old_ambiguous',*features]}
    (OUT/'run_start.json').write_text(json.dumps(pre,indent=2),encoding='utf-8')
    plans=[('count_logistic',xbase),('full_content_catboost',xfull),('full_content_logistic',xfull)]
    allpred=[]; allfold=[]; warn=[]
    for name,X in plans:
        sums=np.zeros(len(y)); coverage=np.zeros(len(y),int)
        for repeat in range(5):
            splitter=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED+repeat)
            for fold,(train,test) in enumerate(splitter.split(X,y)):
                seed=SEED+(5*1000 if name=='full_content_catboost' else 1000)+repeat*10+fold
                if name=='full_content_catboost':
                    model=CatBoostClassifier(iterations=350,depth=3,learning_rate=0.03,l2_leaf_reg=10,random_seed=seed,loss_function='Logloss',verbose=False,allow_writing_files=False,thread_count=8)
                else:
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=5000,random_state=seed))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always');model.fit(X[train],y[train])
                    warn += [{'model':name,'repeat':repeat,'fold':fold,'warning':str(w.message)} for w in caught]
                p=model.predict_proba(X[test])[:,1]
                sums[test]+=p;coverage[test]+=1
                allfold.append({'model':name,'repeat':repeat,'fold':fold,'n':len(test),'events':int(y[test].sum()),**metric(y[test],p,ids[test])})
            print(f'{name}: repeat {repeat+1}/5 completed',flush=True)
        assert (coverage==5).all()
        p=sums/coverage
        allpred.append(pd.DataFrame({ID:ids,'label_v1':historical.label_v1,'upward_revision':y,'model':name,'probability':p,'oof_count':coverage}))
        print(json.dumps({'model':name,**metric(y,p,ids)}),flush=True)
    pred=pd.concat(allpred,ignore_index=True)
    pred.to_parquet(OUT/'mean_oof_predictions.parquet',index=False)
    pd.DataFrame(allfold).to_csv(OUT/'fold_metrics.csv',index=False)
    (OUT/'warnings.json').write_text(json.dumps(warn,indent=2),encoding='utf-8')
    frame=pred.pivot(index=ID,columns='model',values='probability').loc[ids]
    summary={name:metric(y,frame[name].to_numpy(),ids) for name,_ in plans}
    old=pd.read_parquet(files[3]).query("cutoff == '2015Q4' and model == 'count_logistic'").set_index(ID).loc[ids,'probability'].to_numpy()
    baseline=frame.count_logistic.to_numpy()
    reproduction={'max_count_baseline_difference_from_original':float(np.max(np.abs(old-baseline))), 'original_baseline_metrics':metric(y,old,ids)}
    rng=np.random.default_rng(SEED+20260905)
    groups=[np.flatnonzero(y==k) for k in [0,1]]
    draw={name:{k:[] for k in ['auprc','auroc','hits_at_40']} for name,_ in plans[1:]}
    for b in range(2000):
        idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        mbase=metric(y[idx],baseline[idx],ids[idx])
        for name,_ in plans[1:]:
            mm=metric(y[idx],frame[name].to_numpy()[idx],ids[idx])
            for k in draw[name]:draw[name][k].append(mm[k]-mbase[k])
    ci={name:{k:{'difference':summary[name][k]-summary['count_logistic'][k], 'ci95':np.quantile(v,[.025,.975]).tolist()} for k,v in values.items()} for name,values in draw.items()}
    result={'finished_utc':datetime.now(timezone.utc).isoformat(),'cohort_n':430,'upgrades':46,'metrics':summary,'paired_differences':ci,'baseline_reproduction':reproduction,'warning_count':len(warn),
            'clear_primary_increment':bool(ci['full_content_catboost']['auprc']['ci95'][0]>0 and ci['full_content_catboost']['hits_at_40']['difference']>0),
            'interpretation_boundary':'Post hoc repeated OOF prediction of later knowledge upgrades; not prospective or independent regulatory validation.'}
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame([{'model':n,**m} for n,m in summary.items()]).to_csv(OUT/'metrics.csv',index=False)
    exchange=pd.DataFrame({ID:ids,'label_v1':historical.label_v1,'upward_revision':y})
    for name,_ in plans:
        score=frame[name].to_numpy(); order=np.lexsort((ids.astype(str),-score)); ranks=np.empty(len(ids),int);ranks[order]=np.arange(1,len(ids)+1)
        exchange[f'rank_{name}']=ranks;exchange[f'probability_{name}']=score
    exchange.to_csv(OUT/'all_drug_rankings.csv',index=False)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
