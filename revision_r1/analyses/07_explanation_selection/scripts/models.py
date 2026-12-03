from common import *
from dataclasses import dataclass
from typing import Any
import joblib
import sys,types
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor,as_completed
@dataclass(frozen=True)
class Candidate:
 name:str
 kind:str
 feature_set:str
 parameter:Any=None
def fit(X,y,c):
 m=make_pipeline(StandardScaler(),LogisticRegression(C=c,solver='saga',l1_ratio=1,max_iter=S['l1']['max_iter'],tol=1e-5,random_state=20261126))
 with warnings.catch_warnings(record=True) as ws:
  warnings.simplefilter('always');m.fit(X,y)
 if any(issubclass(w.category,ConvergenceWarning) for w in ws): raise RuntimeError(f'L1 convergence failed C={c}')
 return m
def task(rep,fold,a,b,X,y,T):
 with threadpool_limits(limits=1):
  scores=[]
  cache=O/f'l1_inner_repeat_{rep}_fold_{fold}.json'
  completed=json.loads(cache.read_text()) if cache.exists() else {}
  cvfile=O/'l1_cv_selection_resume.csv'
  if cvfile.exists():
   old=pd.read_csv(cvfile);old=old[(old['repeat']==rep)&(old.fold==fold)]
   for _,r in old.iterrows():completed[str(float(r.C))]=float(r.inner_rps)
  for c in S['l1']['C_grid']:
   if str(float(c)) in completed:
    scores.append(completed[str(float(c))]);continue
   p=np.zeros((len(a),3));convergence=[]
   for inner,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20260826).split(X[a],y[a])):
    m=fit(X[a[tr]],y[a[tr]],c);p[va]=m.predict_proba(X[a[va]])
    convergence.append({'inner_fold':inner,'n_iter':int(m[-1].n_iter_.max()),'max_iter':S['l1']['max_iter'],'converged':True})
    (O/f'l1_convergence_repeat_{rep}_fold_{fold}_C_{c}.json').write_text(json.dumps(convergence,indent=2),encoding='utf-8')
   scores.append(float(losses(y[a],p).mean()))
   completed[str(float(c))]=scores[-1]
   cache.write_text(json.dumps(completed,indent=2),encoding='utf-8')
  c=S['l1']['C_grid'][int(np.argmin(scores))];m=fit(X[a],y[a],c)
  prediction=m.predict_proba(T if rep==-1 else X[b])
  np.savez(O/f'l1_outer_repeat_{rep}_fold_{fold}.npz',indices=b,probabilities=prediction,C=c)
  return rep,fold,b,prediction,c,scores,m if rep==-1 else None
def main():
 require_gate()
 s=read('source_feature_matrix.parquet').sort_values(ID).reset_index(drop=True);t=read('target_feature_matrix.parquet').sort_values(ID).reset_index(drop=True)
 X=s[COLS].to_numpy(float);y=s.state.to_numpy(int);T=t[COLS].to_numpy(float)
 # The trusted artifact only needs the original Candidate data container;
 # avoid importing benchmark optional learners or executing its entry point.
 module=types.ModuleType('run_model_benchmark');module.Candidate=Candidate
 sys.modules['run_model_benchmark']=module
 artifact=joblib.load(D/'source_reduced_selected_model.joblib')
 assert artifact['feature_columns']==S['reduced_features']
 p=np.mean([m.predict_proba(t[artifact['feature_columns']].to_numpy(float),thread_count=4) for m in artifact['models']],axis=0)
 frozen=read('target_reduced_evaluated_predictions.parquet').set_index(ID).loc[t[ID]]
 gap=float(np.max(np.abs(p-probs(frozen,'raw_'))));assert gap<1e-10
 def export(p,df,file):
  z=df[[ID,'state']].copy()
  for k in range(3):z[f'probability_state_{k}']=p[:,k]
  z.to_parquet(O/file,index=False)
 export(p,t,'reduced_target_predictions.parquet')
 params=[]
 def tree_params(ms):
  leaf=sum(int(len(m.get_leaf_values())) for m in ms)
  thresholds=sum(int(np.round(np.log2(m.get_tree_leaf_counts())).sum()) for m in ms)
  return leaf,thresholds
 from catboost import CatBoostClassifier
 full=[]
 for f in sorted((R/'models').glob('source_model_*.cbm')):
  m=CatBoostClassifier();m.load_model(str(f));full.append(m)
 for name,cols,ms in [('locked',COLS,full),('reduced',artifact['feature_columns'],artifact['models'])]:
  leaf,thr=tree_params(ms);n=leaf+thr
  params.append({'model':name,'input_feature_count':len(cols),'nonzero_feature_count':None,'nonzero_coefficients':None,'leaf_values':leaf,'split_threshold_occurrences':thr,'parameter_count_proxy':n,'target_events':48,'development_events':428,'target_events_per_parameter':48/n,'development_events_per_parameter':428/n,'target_events_per_input_feature':48/len(cols),'development_events_per_input_feature':428/len(cols)})
 oof=np.zeros((len(s),3)); rows=[]
 with ProcessPoolExecutor(max_workers=8) as pool:
  jobs=[]
  for rep in range(5):
   for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20260826+rep).split(X,y)):
    jobs.append(pool.submit(task,rep,fold,a,b,X,y,T))
  jobs.append(pool.submit(task,-1,-1,np.arange(len(s)),np.array([],int),X,y,T))
  for future in as_completed(jobs):
   rep,fold,b,p,c,scores,m=future.result()
   rows.extend({'repeat':rep,'fold':fold,'C':cc,'inner_rps':v,'selected':cc==c} for cc,v in zip(S['l1']['C_grid'],scores))
   if rep==-1:
    export(p,t,'l1_target_predictions.parquet');joblib.dump(m,O/'l1_model.joblib')
    coef=m[-1].coef_;nz=int((coef!=0).sum());nf=int(np.any(coef!=0,axis=0).sum());n=nz+len(m[-1].intercept_)
    params.append({'model':'l1','input_feature_count':len(COLS),'nonzero_feature_count':nf,'nonzero_coefficients':nz,'intercepts':len(m[-1].intercept_),'parameter_count_proxy':n,'target_events':48,'development_events':428,'target_events_per_parameter':48/n,'development_events_per_parameter':428/n,'target_events_per_input_feature':48/len(COLS),'development_events_per_input_feature':428/len(COLS),'selected_C':c})
    pd.DataFrame({'feature':COLS,**{f'coefficient_state_{k}':coef[k] for k in range(3)}}).to_csv(O/'l1_coefficients.csv',index=False)
   else:oof[b]+=p/5
   pd.DataFrame(rows).to_csv(O/'l1_cv_selection.csv',index=False)
   print(f'completed repeat={rep} fold={fold} C={c}',flush=True)
 export(oof,s,'l1_source_oof_predictions.parquet')
 pd.DataFrame(params).to_csv(O/'model_parameter_counts.csv',index=False)
 savej({'trusted_artifact':str(D/'source_reduced_selected_model.joblib'),'reduced_prediction_max_absolute_difference':gap,'development_n':len(s),'target_n':len(t),'development_state2_events':int(sum(y==2))},'models_checks.json')
if __name__=='__main__':main()
