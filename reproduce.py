"""Rebuild aggregate feature matrices, run frozen models, and re-evaluate target results."""
from pathlib import Path
import argparse,importlib.util,json,shutil,sys,subprocess
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT=Path(__file__).resolve().parent
MAIN=ROOT/'02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2'
ID='analysis_active_moiety_id'

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args()
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 checks={}
 data=MAIN/'outputs';work=out/'rebuilt';work.mkdir()
 for cohort in ['source','target']:
  for suffix in ['strict_snapshot_analysis','strict_snapshot_quarter_panel','report_context_features','report_context_quarter_panel']:
   name=f'{cohort}_{suffix}.parquet';shutil.copy2(data/name,work/name)
 spec=importlib.util.spec_from_file_location('feature_builder',MAIN/'scripts/build_feature_matrices.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.OUTPUT=work;m.main()
 for cohort in ['source','target']:
  frozen=pd.read_parquet(data/f'{cohort}_feature_matrix.parquet');rebuilt=pd.read_parquet(work/f'{cohort}_feature_matrix.parquet')
  pd.testing.assert_frame_equal(frozen,rebuilt,check_exact=False,rtol=1e-12,atol=1e-12);checks[cohort+'_feature_rebuild']=True
 target=pd.read_parquet(work/'target_feature_matrix.parquet');source=pd.read_parquet(work/'source_feature_matrix.parquet')
 meta=json.loads((ROOT/'models/metadata.json').read_text());cols=meta['feature_columns']
 checks['812_264_196']=len(source)==812 and len(target)==264 and len(cols)==196
 checks['disjoint_drug_identities']=not bool(set(source[ID])&set(target[ID]))
 probs=[]
 for file in sorted((ROOT/'models').glob('*.cbm')):
  model=CatBoostClassifier();model.load_model(str(file));probs.append(model.predict_proba(target[cols].to_numpy(float)))
 checks['five_source_models']=len(probs)==5
 p=np.mean(probs,axis=0);blind=pd.read_parquet(data/'target_label_blind_predictions.parquet').set_index(ID).loc[target[ID]]
 checks['blind_checkpoint_has_no_outcomes']='state' not in blind.columns
 gap=float(np.max(np.abs(p-blind[[f'raw_probability_state_{i}' for i in range(3)]].to_numpy())))
 checks['native_predictions_match']=gap<1e-12
 y=target.state.to_numpy(int);rps=float(np.mean((np.cumsum(p,axis=1)[:,:2]-(y[:,None]<=np.arange(2)))**2))
 order=np.argsort(-p[:,2],kind='stable');hits=np.cumsum(y[order]==2);review={f'hits_at_{k}':int(hits[k-1]) for k in [10,20,40]};review['k50']=int(np.flatnonzero(hits>=24)[0]+1)
 checks['primary_rps']=abs(rps-0.17095433448851247)<1e-12
 checks['review_yield']=list(review.values())==[9,16,27,35]
 # Replay the original unlabeled-target EM algorithm without importing optional model libraries.
 from scipy.special import softmax
 prior=np.asarray(meta['source_prior'],float);prior/=prior.sum()
 temp=softmax(np.log(np.clip(p,1e-10,1))/meta['temperature'],axis=1);q=prior.copy()
 for _ in range(1000):
  adj=np.clip(temp*(q/prior),1e-10,1);adj/=adj.sum(axis=1,keepdims=True);new=(len(p)*adj.mean(axis=0)+50*prior)/(len(p)+50)
  if np.max(np.abs(new-q))<1e-10:q=new;break
  q=new
 adj=np.clip(temp*(q/prior),1e-10,1);adj/=adj.sum(axis=1,keepdims=True)
 shiftcols=[f'label_shift_probability_state_{i}' for i in range(3)]
 checks['unlabeled_em_checkpoint']=bool(np.allclose(adj,blind[shiftcols].to_numpy(),rtol=0,atol=1e-10))
 result=target[[ID]].copy()
 for i in range(3):result[f'probability_state_{i}']=p[:,i]
 result.to_csv(out/'regenerated_target_predictions.csv',index=False)
 subprocess.run([sys.executable,str(ROOT/'companion/run_checks.py'),'--out',str(out/'companion_results')],check=True)
 report={'all_pass':all(checks.values()),'checks':checks,'rps':rps,'review':review,'native_prediction_max_difference':gap,'estimated_target_prior':q.tolist(),'python':sys.version,'scope':'Aggregate-feature rebuild, saved-model inference, sensitivity replay, metric and evidence export; no fresh model fitting.'}
 (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 if not report['all_pass']:raise AssertionError([k for k,v in checks.items() if not v])
 print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))

if __name__=='__main__':main()
