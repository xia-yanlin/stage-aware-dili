"""All fits use source only; imports never execute frozen repository scripts."""
from common import *
import hashlib,sys,time
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def baseline():
    target=pd.read_parquet(DATA/'target_evaluated_predictions.parquet').sort_values(ID).reset_index(drop=True)
    y=target.state.to_numpy(int);p=target[[f'raw_probability_state_{i}' for i in range(3)]].to_numpy()
    values={'rps':performance(y,p)['rps'],**{k:int(v) for k,v in rank_metrics(y,p[:,2]).items() if k.startswith('hits') or k=='k50'}}
    for name,col in [('count','log_observed_dili'),('ic025','ic025')]:
        d=rank_metrics(y,target[col].to_numpy(),True)
        values.update({name+'_hits40':int(d['hits40']),name+'_k50':int(d['k50'])})
    expected=SPEC['baseline_expected'];checks={k:abs(values[k]-v)<=expected['tolerance'] for k,v in expected.items() if k!='tolerance'}
    matrix=align(pd.read_parquet(DATA/'target_feature_matrix.parquet'),target[ID]); meta=json.loads((REPO/'models/metadata.json').read_text())
    native=[]
    for j in range(1,6):
        model=CatBoostClassifier();model.load_model(str(REPO/f'models/source_model_{j}.cbm'))
        native.append(model.predict_proba(matrix[meta['feature_columns']].to_numpy(float)))
    values['native_max_abs_gap']=float(np.max(np.abs(np.mean(native,axis=0)-p)))
    checks['native_inference']=values['native_max_abs_gap']<1e-12
    savejson({'values':values,'checks':checks,'all_pass':all(checks.values())},'baseline_verification.json')
    print('BASELINE',values,checks,flush=True)
    if not all(checks.values()):raise RuntimeError('Baseline failure: stop all analyses')

def main():
    baseline()
    s=pd.read_parquet(DATA/'source_feature_matrix.parquet').sort_values(ID).reset_index(drop=True)
    t=pd.read_parquet(DATA/'target_feature_matrix.parquet').sort_values(ID).reset_index(drop=True)
    assert len(s)==812 and len(t)==264 and not set(s[ID])&set(t[ID])
    y=s.state.to_numpy(int); folds=[];audit=[]
    for r in range(5):
        for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20260826+r).split(s,y)):
            folds.append((r,f,tr,te))
            audit.extend({ID:s.loc[i,ID],'repeat':r,'fold':f,'state':int(y[i])} for i in te)
    pd.DataFrame(audit).to_csv(OUT/'source_cv_assignments.csv',index=False)
    archive=pd.read_parquet(DATA/'source_repeated_oof_predictions.parquet')
    source=align(archive.loc[archive.model.eq('catboost_full_d5')],s[ID])
    target=align(pd.read_parquet(DATA/'target_evaluated_predictions.parquet'),t[ID])
    for cohort,fr,p in [('source_oof',s,source[PC].to_numpy()),('target',t,target[[f'raw_probability_state_{i}' for i in range(3)]].to_numpy())]:
        out=fr[[ID,'state']].copy();out[PC]=p;out.to_parquet(OUT/f'{cohort}_F0_predictions.parquet',index=False)
    fitlog=[]
    for name in ['F1','F2','F3','F4','F5']:
        dest=OUT/f'target_{name}_predictions.parquet'
        if dest.exists():print('resume cached',name,flush=True);continue
        columns=SPEC['feature_sets'][name]['included'];X=s[columns].to_numpy(float);Xt=t[columns].to_numpy(float)
        sums=np.zeros((len(s),3));counts=np.zeros(len(s),int)
        for r,f,tr,te in folds:
            start=time.time();seed=20260826+11000+10*r+f
            model=CatBoostClassifier(iterations=450,depth=5,learning_rate=.035,l2_leaf_reg=8,loss_function='MultiClass',random_seed=seed,verbose=False,allow_writing_files=False,thread_count=4)
            model.fit(X[tr],y[tr]); sums[te]+=model.predict_proba(X[te]);counts[te]+=1
            fitlog.append({'feature_set':name,'repeat':r,'fold':f,'seed':seed,'seconds':time.time()-start})
            if f==4:print(name,'OOF repeat',r+1,'done',flush=True)
        assert (counts==5).all()
        frame=s[[ID,'state']].copy();frame[PC]=sums/counts[:,None];frame.to_parquet(OUT/f'source_oof_{name}_predictions.parquet',index=False)
        ps=[];modeldir=WP/'models'/name;modeldir.mkdir(parents=True,exist_ok=True)
        for j,seed in enumerate(SPEC['model']['full_fit_seeds']):
            model=CatBoostClassifier(iterations=450,depth=5,learning_rate=.035,l2_leaf_reg=8,loss_function='MultiClass',random_seed=seed,verbose=False,allow_writing_files=False,thread_count=4)
            model.fit(X,y);ps.append(model.predict_proba(Xt));model.save_model(str(modeldir/f'source_model_{j+1}.cbm'))
        frame=t[[ID,'state']].copy();frame[PC]=np.mean(ps,axis=0);frame.to_parquet(dest,index=False)
        print(name,'COMPLETE',flush=True)
        pd.DataFrame(fitlog).to_csv(OUT/'fit_log.csv',index=False)
    X=s[['log_observed_dili']].to_numpy(); sums=np.zeros((len(s),3))
    for r,f,tr,te in folds:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=5000,random_state=20260826+1000+10*r+f))
        model.fit(X[tr],y[tr]);sums[te]+=model.predict_proba(X[te])
    frame=s[[ID,'state']].copy();frame[PC]=sums/5;frame['raw_score']=s.log_observed_dili;frame.to_parquet(OUT/'source_oof_case_count_predictions.parquet',index=False)
    pv=pd.read_parquet(DATA/'pv_univariate_target_predictions.parquet');pv=align(pv.loc[pv.feature.eq('log_observed_dili')],t[ID])
    pv['raw_score']=t.log_observed_dili.to_numpy();pv.to_parquet(OUT/'target_case_count_predictions.parquet',index=False)
    f1=pd.read_parquet(OUT/'source_oof_F1_predictions.parquet');observed=performance(y,f1[PC].to_numpy())['rps']
    ref=pd.read_csv(DATA/'source_catboost_block_ablation.csv').set_index('feature_set').loc['full_no_phenotype','ranked_probability_score']
    savejson({'F1_rps':observed,'archived_full_no_phenotype_rps':float(ref),'difference':float(observed-ref),'close_within_0_003':bool(abs(observed-ref)<.003),'explanation':'Identical CV partitions and hyperparameters; common F0 model seeds used for all new sets, archived ablation used set-specific seeds.'},'F1_reproduction_check.json')
    print('ALL FITS DONE',flush=True)

if __name__=='__main__':main()
